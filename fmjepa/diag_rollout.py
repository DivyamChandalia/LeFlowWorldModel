"""Multi-step rollout error (copy ratio h1..h5, same val windows/targets as lewm_fm.evaluate) under different
ways of producing each step's prediction: one sample with K Euler steps (K=1 = the s=0 mean output), or the
average of M samples fed back. usage: diag_rollout.py <run> [<run> ...]"""
import os
import sys
import numpy as np
import torch
from lewm_fm import CKPT, FS, LeWMFM, make_data, recalib_bn
from train import to_img, ridge_fit, ridge_pred


@torch.no_grad()
def run(name, R=int(os.environ.get("R", 5)), n_val=int(os.environ.get("NVAL", 512))):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    data_kind = a.get("data", "pusht")
    probe_positions = bool(os.environ.get("PROBE"))
    if probe_positions and data_kind != "pusht":
        raise ValueError("PROBE reports agent and block position errors for Push-T checkpoints")
    data = make_data(data_kind, a["H"])
    DEV = os.environ.get("DEV", "cuda")
    m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=4, A=getattr(data, "A", 2),
               head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4)).to(DEV)
    m.load_state_dict(ck["model"])
    m.enc_zero = a.get("enc_zero", False)
    recalib_bn(m, data, DEV, bs=32, n_batches=64)
    m.eval()
    H, D, dev = m.H, m.D, DEV
    L = H - 1 + R
    ep = data.ep_idx
    end = data.val_starts + FS * L  # the window must stay inside the data and inside one episode
    ok = data.val_starts[(end < len(ep)) & (ep[np.minimum(end, len(ep) - 1)] == ep[data.val_starts])]
    vs = np.random.RandomState(3).choice(ok, min(n_val, len(ok)), replace=False)
    pix, act, st = data.get(vs, P=L)
    act = act.to(dev)
    B = len(vs)
    g = torch.Generator(device=dev).manual_seed(2)
    pf = pix.flatten(0, 1)
    z = []
    for i in range(0, len(pf), 64):
        x = to_img(pf[i:i + 64], dev)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            z.append(m.encode(x, torch.randn(len(x), D, device=dev, generator=g)).float())
    z = torch.cat(z).view(B, L + 1, D)
    zc = z[:, H - 1]
    Wp = None
    if probe_positions:
        # Fit on normalized training targets. Means cancel in residuals, so only the scale must be undone.
        ps = np.random.RandomState(0).choice(data.train_starts, 4096, replace=False)
        ppix, _, pst = data.get(ps, P=0)
        zp = []
        for i in range(0, len(ps), 64):
            with torch.autocast(DEV, dtype=torch.bfloat16):
                zp.append(m.encode(to_img(ppix[i:i + 64, 0], dev), torch.randn(len(ps[i:i + 64]), D, device=dev, generator=g)).float())
        Wp = ridge_fit(torch.cat(zp), pst[:, 0, :4].float().to(dev))
        positions = st[:, :, :4].float().to(dev)
        position_scale = torch.as_tensor(data.state_scale[:4], device=dev)
        true_positions = positions[:, H:]
        decoded = ridge_pred(Wp, z[:, H:].reshape(-1, D)).view(B, R, 4)
        floor = (decoded - true_positions) * position_scale
        print("  probe floor (true latents) agent/block err per h (simulator units): " + "  ".join(
            f"h{k + 1} {floor[:, k, :2].norm(dim=-1).mean():.1f}/{floor[:, k, 2:4].norm(dim=-1).mean():.1f}" for k in range(R)), flush=True)
        cp = (positions[:, H - 1:H] - true_positions) * position_scale
        print("  copy-last (true state)  agent/block err per h (simulator units): " + "  ".join(
            f"h{k + 1} {cp[:, k, :2].norm(dim=-1).mean():.1f}/{cp[:, k, 2:4].norm(dim=-1).mean():.1f}" for k in range(R)), flush=True)
    modes = [("det", 1, 1)] if m.pred_kind == "det" else \
        [("sample K=1 (mean)", 1, 1), ("sample K=4", 4, 1), ("sample K=16", 16, 1), ("mean of 8, K=4", 4, 8),
         ("mean of 8, K=16", 16, 8)]
    if getattr(m, "shortcut", False):  # step sizes the shortcut model was trained on, + its d_min mean
        modes = [("mean (d_min, s=0)", 1, 1, True), ("sample K=1 (d=1)", 1, 1, False),
                 ("sample K=4 (d=1/4)", 4, 1, False), ("sample K=8 (d=1/8)", 8, 1, False),
                 ("mean of 8, K=4", 4, 8, False), ("mean of 8, K=8", 8, 8, False)]
    else:
        modes = [md + (False,) for md in modes]
    print(f"== {name}", flush=True)
    taus = [float(t) for t in os.environ.get("TAUS", "1.0").split(",")] if m.df else [None]
    hgs = [tuple(float(v) for v in h.split(":")) for h in os.environ.get("HG", "0:0.5").split(",")] if m.df \
        else [(0.0, 0.5)]  # "w:tau_low,..."
    for tau, (w, tl), (label, K, M, fdm) in [(t, h, md) for t in taus for h in hgs for md in modes]:
        if m.pred_flow is not None:
            m.pred_flow.force_dmin = fdm
        if tau is not None:
            m.tau_ctx, m.hg_w, m.hg_tau = tau, w, tl
            label = f"{label} tau_ctx={tau}" + (f" HG w={w} tau_lo={tl}" if w > 0 else "")
        m.K_pred = K
        gp = torch.Generator(device=dev).manual_seed(5)
        win = z[:, :H].clone()
        crs, phys = [], []
        for k in range(R):
            a_ = act[:, k:k + H]
            outs = []
            for _ in range(M):
                with torch.autocast(DEV, dtype=torch.bfloat16):
                    outs.append(m.predict(win, a_, torch.randn(B, H, D, device=dev, generator=gp)).float()[:, -1])
            zh = torch.stack(outs).mean(0)
            win = torch.cat([win[:, 1:], zh[:, None]], 1)
            tgt = z[:, H + k]
            crs.append(float(((zh - tgt) ** 2).mean() / ((zc - tgt) ** 2).mean()))
            if Wp is not None:
                e = (ridge_pred(Wp, zh) - true_positions[:, k]) * position_scale
                phys.append((float(e[:, :2].norm(dim=-1).mean()), float(e[:, 2:4].norm(dim=-1).mean())))
        print(f"  {label:18s} " + "  ".join(f"h{k + 1} {c:.2f}" for k, c in enumerate(crs)), flush=True)
        if phys:
            print(f"  {label:18s} PHYS agent/block " + "  ".join(f"h{k + 1} {a_:.1f}/{b_:.1f}" for k, (a_, b_) in enumerate(phys)), flush=True)


for n in sys.argv[1:]:
    run(n)
