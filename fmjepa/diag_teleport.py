"""Teleport-transition evaluation on visual pointmaze-teleport. Windows whose predicted step (frame H-1 -> H, FS env
steps) crosses a teleport, i.e. the next position is one of 3 exits chosen uniformly at random.
Latent -> xy via a ridge probe fit on train frames. Per window, M flow samples (or LeWM's single prediction):
  valid  = fraction of predictions whose probed xy is within R of some exit
  cover  = number of distinct exits reached by >= 1 sample (out of 3)
  d_mean = distance from the probed xy of the mean prediction to its nearest exit
plus energy score (relative to copy) on teleport windows vs ordinary windows.
usage: diag_teleport.py <run> [<run> ...]   env: M (16), K (4), R (2.0)"""
import os
import sys
import numpy as np
import torch
from lewm_fm import CKPT, FS, LeWMFM, make_data, recalib_bn
from train import ridge_fit, ridge_pred, to_img

EXITS = np.array([[0.0, 20.0], [24.0, 0.0], [36.0, 20.0]])  # pointmaze-teleport outbound teleports (from data)


@torch.no_grad()
def run(name, M=int(os.environ.get("M", 16)), K=int(os.environ.get("K", 4)), R=float(os.environ.get("R", 2.0))):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    data = make_data(a["data"], a["H"])
    DEV = os.environ.get("DEV", "cuda")
    m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=K, A=data.A,
               head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4)).to(DEV)
    m.load_state_dict(ck["model"])
    m.enc_zero = a.get("enc_zero", False)
    recalib_bn(m, data, DEV, bs=32, n_batches=64)
    m.eval()
    H, D, dev = m.H, m.D, DEV
    g = torch.Generator(device=dev).manual_seed(2)

    def enc(pix):
        out = []
        for i in range(0, len(pix), 128):
            x = to_img(pix[i:i + 128], dev)
            with torch.autocast(DEV, dtype=torch.bfloat16):
                out.append(m.encode(x, torch.randn(len(x), D, device=dev, generator=g)).float())
        return torch.cat(out)

    # xy probe (raw coordinates) on train frames
    ps = np.random.RandomState(0).choice(data.train_starts, int(os.environ.get("NPROBE", 6144)), replace=False)
    Wp = ridge_fit(enc(data.get(ps, P=0)[0][:, 0]), torch.from_numpy(data.qpos[ps, :2]).float().to(dev))
    # windows: teleport occurs between frame H-1 and H
    q = data.qpos[:, :2]
    vs = data.val_starts
    a0, a1 = vs + FS * (H - 1), vs + FS * H
    ok = a1 < len(q)
    vs, a0, a1 = vs[ok], a0[ok], a1[ok]
    jumpw = np.array([np.any(np.linalg.norm(q[s + 1:e + 1] - q[s:e], axis=1) > 2) for s, e in zip(a0, a1)])
    same_ep = data.ep_idx[np.minimum(a1, len(q) - 1)] == data.ep_idx[vs]
    tele = vs[jumpw & same_ep]
    rng = np.random.RandomState(3)
    ordi = rng.choice(vs[~jumpw & same_ep], min(512, len(tele) * 4), replace=False)
    res = {}
    for tag, S in (("teleport", tele), ("ordinary", ordi)):
        pix, act, _ = data.get(S, P=H)
        B = len(S)
        if tag == "teleport" and os.environ.get("MASK_POSTJUMP"):
            # leakage control (reviewer): actions after the jump inside the block that spans it were chosen by the data
            # policy after landing; replace them with the mean action (0 after normalisation)
            act = act.clone()
            for b, s0 in enumerate(S):
                st = s0 + FS * (H - 1)
                j = int(np.argmax(np.linalg.norm(q[st + 1:st + FS + 1] - q[st:st + FS], axis=1) > 2))
                act[b, H - 1, 2 * (j + 1):] = 0.0
            print(f"MASK_POSTJUMP: post-jump actions zeroed in {B} teleport windows", flush=True)
        z = enc(pix.flatten(0, 1)).view(B, H + 1, D)
        act = act.to(dev)
        gp = torch.Generator(device=dev).manual_seed(5)
        n_s = M if m.pred_kind != "det" else 1
        xs = []
        for _ in range(n_s):
            with torch.autocast(DEV, dtype=torch.bfloat16):
                xs.append(m.predict(z[:, :H], act[:, :H], torch.randn(B, H, D, device=dev, generator=gp)).float()[:, -1])
        xs = torch.stack(xs)  # (n_s, B, D)
        tgt, zc = z[:, H], z[:, H - 1]
        t1 = (xs - tgt).norm(dim=-1).mean()
        t2 = (xs[:, None] - xs[None]).norm(dim=-1).sum((0, 1)).mean() / max(n_s * (n_s - 1), 1)
        es = float((t1 - 0.5 * t2) / (zc - tgt).norm(dim=-1).mean())
        mean_pred = xs.mean(0)
        if m.pred_kind != "det":  # flow mean = 1-step s=0 output
            Kk, m.K_pred = m.K_pred, 1
            with torch.autocast(DEV, dtype=torch.bfloat16):
                mean_pred = m.predict(z[:, :H], act[:, :H], torch.randn(B, H, D, device=dev)).float()[:, -1]
            m.K_pred = Kk
        xy = ridge_pred(Wp, xs.flatten(0, 1)).view(n_s, B, 2).cpu().numpy()
        dist = np.linalg.norm(xy[..., None, :] - EXITS[None, None], axis=-1)  # (n_s, B, 3)
        near = dist.min(-1)
        which = dist.argmin(-1)
        valid = float((near < R).mean())
        cover = float(np.mean([len(set(which[:, b][near[:, b] < R].tolist())) for b in range(B)]))
        xym = ridge_pred(Wp, mean_pred).cpu().numpy()
        d_mean = float(np.linalg.norm(xym[:, None] - EXITS[None], axis=-1).min(-1).mean())
        xy_true = ridge_pred(Wp, tgt).cpu().numpy()
        probe_err = float(np.linalg.norm(xy_true - q[S + FS * H], axis=-1).mean())
        res[tag] = dict(n=B, es=es, valid=valid, cover=cover, d_mean=d_mean, probe_err=probe_err)
        if os.environ.get("EXTRA"):  # reviewer controls: model-independent coordinates + exit separability
            xy_t = q[S + FS * H]  # true next position
            xy_prev = q[S + FS * (H - 1)]
            e1 = np.linalg.norm(xy - xy_t[None], axis=-1).mean()
            e2 = (np.linalg.norm(xy[:, None] - xy[None], axis=-1).sum((0, 1)) / max(n_s * (n_s - 1), 1)).mean()
            es_xy = float((e1 - 0.5 * e2) / np.linalg.norm(xy_prev - xy_t, axis=-1).mean())
            line = f"{name} {tag:8s} EXTRA probe_err {probe_err:.3f}  ES_xy {es_xy:.3f}"
            if tag == "teleport":
                lab = np.linalg.norm(xy_t[:, None] - EXITS[None], axis=-1).argmin(-1)  # true exit of each window
                zt = tgt.cpu().numpy()
                cents = np.stack([zt[lab == k].mean(0) for k in range(3) if (lab == k).any()])
                within = np.mean([np.linalg.norm(zt[lab == k] - zt[lab == k].mean(0), axis=-1).mean() for k in range(3) if (lab == k).any()])
                between = np.mean([np.linalg.norm(cents[i] - cents[j]) for i in range(len(cents)) for j in range(i + 1, len(cents))])
                acc = float((np.linalg.norm(xy_true[:, None] - EXITS[None], axis=-1).argmin(-1) == lab).mean())
                line += f"  exit_sep(between/within) {between / within:.2f}  exit_acc_probe {acc:.2f}  n_exit {np.bincount(lab, minlength=3).tolist()}"
            print(line, flush=True)
        if tag == "teleport" and os.environ.get("DUMP"):  # per-sample probed xy for offline analysis
            np.savez(os.environ["DUMP"], xy=xy, xy_true=q[S + FS * H], xy_pre=q[S + FS * (H - 1)], xy_mean=xym,
                     xy_true_probe=xy_true)
        print(f"{name} {tag:8s} n={B:4d} ES {es:.3f}" + (f"  valid {valid:.2f} cover {cover:.2f}/3  d_mean {d_mean:.2f}"
              f"  (probe err on true target {probe_err:.2f})" if tag == "teleport" else ""), flush=True)
    return res


for n in sys.argv[1:]:
    run(n)
