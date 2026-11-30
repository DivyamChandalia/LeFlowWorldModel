"""Train + evaluate an FM-encoder JEPA (see model.py) on PushT.

Variants are flags. Writes runs/<name>/{log.jsonl, result.json}; saves weights only with --save.
"""
import argparse
import copy
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from module import SIGReg  # noqa: E402
from model import FMJEPA  # noqa: E402

CACHE = Path.home() / ".stable_worldmodel/fmjepa_cache"
RUNS = Path(__file__).resolve().parent / "runs"
FS = int(os.environ.get("FMJEPA_FS", 5))  # frameskip (env steps per predicted transition); default 5
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def angular_error(angle, target):
    """Smallest absolute difference in radians, including unwrapped angles."""
    return np.abs((angle - target + np.pi) % (2 * np.pi) - np.pi)


# ----------------------------------------------------------------------------- data
class Data:
    def __init__(self, P, n_val_eps=50, seed=0):
        self.P = P
        meta = np.load(CACHE / "meta.npz")
        self.pix = np.load(CACHE / "pixels_112.npy", mmap_mode="r")
        act = np.nan_to_num(meta["action"].astype(np.float32))
        mu, sd = act.mean(0), act.std(0) + 1e-6
        self.act = (act - mu) / sd
        ang = meta["block_pose"][:, 2]
        st = np.concatenate([meta["pos_agent"], meta["block_pose"][:, :2],
                             np.sin(ang)[:, None], np.cos(ang)[:, None]], 1).astype(np.float32)
        self.state_mean = st.mean(0)
        self.state_scale = st.std(0) + 1e-6
        self.state = (st - self.state_mean) / self.state_scale
        self.ep_idx = meta["ep_idx"]
        off, ln = meta["ep_offset"], meta["ep_len"]
        perm = np.random.RandomState(seed).permutation(len(off))
        val_eps = set(perm[:n_val_eps].tolist())
        tr, va = [], []
        for e, (o, L) in enumerate(zip(off, ln)):
            last = o + L - 1 - FS * P
            if last < o:
                continue
            (va if e in val_eps else tr).append(np.arange(o, last + 1))
        self.train_starts = np.concatenate(tr)
        self.val_starts = np.concatenate(va)

    def get(self, starts, P=None):
        P = self.P if P is None else P
        fidx = starts[:, None] + FS * np.arange(P + 1)[None]  # (B, P+1)
        flat = fidx.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        pix = torch.from_numpy(np.ascontiguousarray(self.pix[uniq]))[torch.from_numpy(inv)]
        pix = pix.view(len(starts), P + 1, 3, 112, 112)
        aidx = starts[:, None, None] + FS * np.arange(P)[None, :, None] + np.arange(FS)[None, None]
        act = torch.from_numpy(self.act[aidx].reshape(len(starts), P, FS * 2))
        state = torch.from_numpy(self.state[fidx])
        return pix, act, state

    def loader(self, B, seed):
        q = queue.Queue(maxsize=4)
        rng = np.random.RandomState(seed)

        def work():
            while True:
                s = rng.choice(self.train_starts, B, replace=False)
                pix, act, _ = self.get(s)
                q.put((pix.pin_memory(), act.pin_memory()))

        threading.Thread(target=work, daemon=True).start()
        while True:
            yield q.get()


def to_img(pix, dev, size=112):
    x = pix.to(dev, non_blocking=True).float()
    x = (x - MEAN.to(dev)) / STD.to(dev)
    if x.shape[-1] != size:  # OGBench frames are 64 px; upsample on the GPU
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x


# ----------------------------------------------------------------------------- helpers
def sample_s(B, dev, kind):
    if kind == "uniform":
        return torch.rand(B, device=dev)
    if kind.startswith("logit"):  # logit-normal(mu, 1), e.g. logit-0.8
        mu = float(kind[5:] or 0.0)
        return torch.sigmoid(torch.randn(B, device=dev) + mu)
    raise ValueError(kind)


def eff_rank(z):
    z = z.float() - z.float().mean(0)
    s = torch.linalg.svdvals(z)
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


def ridge_fit(X, Y, lam=1e-3):
    """Ridge on standardized features (scale-invariant: tiny-but-informative latents still probe)."""
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-8
    X = (X - mu) / sd
    X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1).double()
    A = X.T @ X + lam * len(X) * torch.eye(X.size(1), device=X.device, dtype=torch.float64)
    return torch.linalg.solve(A, X.T @ Y.double()), mu, sd


def ridge_pred(Wms, X):
    W, mu, sd = Wms
    X = (X - mu) / sd
    X = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1).double()
    return (X @ W).float()


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


GROUPS = {"agent": [0, 1], "block": [2, 3], "angle": [4, 5]}


def group_r2(pred, y):
    r = r2(pred, y)
    return {g: float(r[i].mean()) for g, i in GROUPS.items()}


def vel_nce(vh, u, tau):
    """InfoNCE in velocity space: pull v_hat_i to its own target velocity u_i, push from u_j.
    Cosine on batch-centered velocities (shared noise => differences come only from conditioning)."""
    mu = u.mean(0, keepdim=True)
    a = F.normalize(vh - mu, dim=-1)
    b = F.normalize(u - mu, dim=-1)
    return F.cross_entropy(a @ b.T / tau, torch.arange(len(a), device=a.device))


def sqdist(a, b):
    """Pairwise squared distances via matmul (no (N, M, D) broadcast)."""
    return (a.pow(2).sum(-1)[:, None] + b.pow(2).sum(-1)[None] - 2 * a @ b.T).clamp_min(0)


def var_hinge(v, gamma=1.0):
    """VICReg-style variance hinge across the batch: gradient does not vanish at collapse."""
    return F.relu(gamma - torch.sqrt(v.var(0) + 1e-4)).mean()


def uniformity(v, t=2.0):
    """Wang & Isola uniformity on batch-centered, normalized vectors (repulsion)."""
    n = F.normalize(v - v.mean(0, keepdim=True), dim=-1)
    d = (2 - 2 * n @ n.T)
    off = ~torch.eye(len(n), dtype=torch.bool, device=n.device)
    return torch.log(torch.exp(-t * d[off]).mean())


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def recalib_bn(model, data, args, dev, n_batches=16, bs=128):
    """Precise BN: recompute BatchNorm running stats with the current weights (train-mode forward through the
    encoder and predictor, as in training). The EMA stats lag the drifting pre-BN features, corrupting eval."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    rng = np.random.RandomState(123)
    H, P, D = args.H, args.P, model.D
    for _ in range(n_batches):
        pix, act, _ = data.get(rng.choice(data.train_starts, bs, replace=False))
        act = act.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = model.frame_feats(to_img(pix.flatten(0, 1), dev))
            T = pix.size(1)
            noise = torch.randn(1, 1, D, device=dev).expand(bs * T, 1, D) if args.lewm_fm else \
                torch.randn(bs * T, 1, D, device=dev)
            if args.det or args.enc_noise == "zero":
                noise = torch.zeros(bs * T, 1, D, device=dev)
            z = model.encode(feats, noise, args.K_enc).view(bs, T, D)
            if not args.seq:
                pf = model.zctx_feats(z[:, :H], act[:, :H - 1]) if args.pred_ctx == "z" else \
                    [f.view(bs, T, *f.shape[1:])[:, H - 1] for f in feats]
                s = torch.rand(bs, device=dev)
                base = z[:, H - 1:H].expand(bs, P, D) if args.pred_resid else None
                model.pred_net(torch.randn(bs, P, D, device=dev), s, pf, act[:, H - 1:], base=base)
    for m in bns:
        m.momentum = 0.1


@torch.no_grad()
def evaluate(model, data, args, dev, n_val=2048, n_probe=6144):
    recalib_bn(model, data, args, dev)
    model.eval()
    P = args.P
    g = torch.Generator(device=dev)
    D = model.D

    def enc_frames(pix_flat, seed_off=0):
        g.manual_seed(1000 + seed_off)
        out = []
        for i in range(0, len(pix_flat), 256):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = model.frame_feats(to_img(pix_flat[i:i + 256], dev))
                n = torch.zeros(len(f[0]), 1, D, device=dev) if (args.det or args.enc_noise == "zero") else \
                    torch.randn(len(f[0]), 1, D, device=dev, generator=g)
                out.append(model.encode(f, n, args.K_enc).float()[:, 0])
        return torch.cat(out)

    # probe fit on train frames
    rs = np.random.RandomState(0)
    ps = rs.choice(data.train_starts, n_probe, replace=False)
    pix, _, st = data.get(ps, P=0)
    zp = enc_frames(pix[:, 0])
    Wp = ridge_fit(zp, st[:, 0].to(dev))

    vs = rs.choice(data.val_starts, n_val, replace=False)
    pix, act, st = data.get(vs)
    st = st.to(dev)
    act = act.to(dev)
    B = len(vs)
    z_all = enc_frames(pix.flatten(0, 1)).view(B, data.P + 1, D)
    z_alt = enc_frames(pix[:, 0], seed_off=7)  # same frames, different encoder noise
    zt = z_all[:, 0]
    res = {}
    res["z_std"] = float(zt.std(0).mean())
    res["z_effrank"] = eff_rank(zt)
    tot_var = float(((zt - zt.mean(0)) ** 2).sum(1).mean())
    res["enc_noise_frac"] = float(((zt - z_alt) ** 2).sum(1).mean() / 2 / max(tot_var, 1e-12))
    res["probe_val_r2"] = group_r2(ridge_pred(Wp, zt), st[:, 0])

    if getattr(args, "pred_ctx", "frame") == "z":
        for K in ([1] if args.det else sorted({1, args.K_pred_eval})):
            res[f"rollout_K{K}"] = rollout_eval(model, data, args, dev, Wp, enc_frames, K=K)
        res["rollout"] = res["rollout_K1"] if args.det else res[f"rollout_K{args.K_pred_eval}"]
        model.train()
        return res

    def run_pred(perm_act=None, perm_frame=None, K=1, seed=0):
        g.manual_seed(2000 + seed)
        outs = []
        for i in range(0, B, 256):
            sl = slice(i, i + 256)
            p0 = pix[sl, 0]
            a = act[sl]
            if perm_frame is not None:
                p0 = pix[perm_frame[sl], 0]
            if perm_act is not None:
                a = act[perm_act[sl]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = model.frame_feats(to_img(p0, dev))
                n = torch.zeros(len(p0), P, D, device=dev) if args.det else \
                    torch.randn(len(p0), P, D, device=dev, generator=g)
                base = None
                zc = getattr(args, "pred_ctx", "frame") == "z"
                if getattr(args, "pred_resid", False) or zc:
                    ne = torch.zeros(len(p0), 1, D, device=dev) if (args.det or args.enc_noise == "zero") else \
                        torch.randn(len(p0), 1, D, device=dev, generator=g)
                    z0 = model.encode(f, ne, args.K_enc)
                    if getattr(args, "pred_resid", False):
                        base = z0.expand(-1, P, -1)
                    if zc:
                        f = model.zctx_feats(z0[:, 0])
                outs.append(model.predict(f, a, n, K, base=base).float())
        return torch.cat(outs)

    perm = torch.from_numpy(np.random.RandomState(1).permutation(B))
    Ks = [1] if args.det else sorted({1, 4, args.K_pred_eval})
    zfut = z_all[:, 1:]
    copy_err = ((zt[:, None] - zfut) ** 2).mean((0, 2))  # per horizon
    pz0 = ridge_pred(Wp, zt)
    for K in Ks:
        zh = run_pred(K=K)
        zh2 = run_pred(K=K, seed=5)
        zsa = run_pred(perm_act=perm.numpy(), K=K)
        zsf = run_pred(perm_frame=perm.numpy(), K=K)
        err = ((zh - zfut) ** 2).mean((0, 2))
        r = {}
        for k in range(P):
            yk = st[:, k + 1]
            r[f"h{k + 1}"] = {
                "norm_mse": float(err[k] / (tot_var / D)),
                "copy_ratio": float(err[k] / copy_err[k]),
                "act_shuffle": float(((zsa[:, k] - zfut[:, k]) ** 2).mean() / err[k]),
                "frame_shuffle": float(((zsf[:, k] - zfut[:, k]) ** 2).mean() / err[k]),
                "sample_var_frac": float(((zh[:, k] - zh2[:, k]) ** 2).sum(1).mean() / 2 / tot_var),
                "probe_pred": group_r2(ridge_pred(Wp, zh[:, k]), yk),
                "probe_pred_shufA": group_r2(ridge_pred(Wp, zsa[:, k]), yk),
                "probe_copy": group_r2(ridge_pred(Wp, zt), yk),
                "probe_true": group_r2(ridge_pred(Wp, zfut[:, k]), yk),
                "delta_pred": group_r2(ridge_pred(Wp, zh[:, k]) - pz0, yk - st[:, 0]),
                "delta_shufA": group_r2(ridge_pred(Wp, zsa[:, k]) - pz0, yk - st[:, 0]),
                "delta_true": group_r2(ridge_pred(Wp, zfut[:, k]) - pz0, yk - st[:, 0]),
            }
        res[f"K{K}"] = r
    model.train()
    return res


@torch.no_grad()
def rollout_eval(model, data, args, dev, Wp, enc_frames, R=5, n=1024, K=4):
    """Autoregressive latent rollout, true actions, history window of H latents:
    z_hat_{t+1} = Pred(z_{t-H+1..t}, a_{t-H+1..t}). Step 1 is the one-step prediction."""
    D, H = model.D, args.H
    ep = data.ep_idx
    L = H - 1 + R  # transitions covered
    end = data.val_starts + FS * L  # the window must stay inside the data and inside one episode
    ok = data.val_starts[(end < len(ep)) & (ep[np.minimum(end, len(ep) - 1)] == ep[data.val_starts])]
    vs = np.random.RandomState(3).choice(ok, min(n, len(ok)), replace=False)
    pix, act, st = data.get(vs, P=L)
    act, st = act.to(dev), st.to(dev)
    B = len(vs)
    z = enc_frames(pix.flatten(0, 1)).view(B, L + 1, D)
    zc = z[:, H - 1]  # current (last observed) latent
    tot = float(((zc - zc.mean(0)) ** 2).sum(1).mean()) / D
    perm = torch.from_numpy(np.random.RandomState(1).permutation(B)).to(dev)
    g = torch.Generator(device=dev)
    resid = getattr(args, "pred_resid", False)

    def step(win, hact, a, seed_noise):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nz = torch.randn(B, 1, D, device=dev, generator=g) if not args.det else torch.zeros(B, 1, D, device=dev)
            if getattr(args, "seq", False):
                a_in = torch.cat([hact, a], 1) if win.size(1) > 1 else a
                return model.predict_seq(win, a_in, nz, K, tau_ctx=args.tau_ctx, resid=resid).float()[:, 0]
            base = win[:, -1:] if resid else None
            return model.predict(model.zctx_feats(win, hact if H > 1 else None), a, nz, K, base=base).float()[:, 0]

    out = {}
    for name in ("true", "shufA", "shufCtx"):
        g.manual_seed(4000)
        win = z[:, :H].clone()
        if name == "shufCtx":
            win = win[perm]
        for k in range(R):
            hact = act[:, k:k + H - 1]
            a = act[:, H - 1 + k:H + k]
            if name == "shufA":
                a = a[perm]
            if name == "shufCtx":
                hact = hact[perm] if k == 0 else hact
            zh = step(win, hact, a, None)
            win = torch.cat([win[:, 1:], zh[:, None]], 1)
            tgt = z[:, H + k]
            err = float(((zh - tgt) ** 2).mean())
            key = f"h{k + 1}"
            if name == "true":
                out[key] = {
                    "norm_mse": err / tot,
                    "copy_ratio": err / float(((zc - tgt) ** 2).mean()),
                    "probe_pred": group_r2(ridge_pred(Wp, zh), st[:, H + k]),
                    "probe_copy": group_r2(ridge_pred(Wp, zc), st[:, H + k]),
                    "probe_true": group_r2(ridge_pred(Wp, tgt), st[:, H + k]),
                }
            elif name == "shufA":
                out[key]["act_shuffle"] = err / (out[key]["norm_mse"] * tot)
                out[key]["probe_pred_shufA"] = group_r2(ridge_pred(Wp, zh), st[:, H + k])
            else:
                out[key]["ctx_shuffle"] = err / (out[key]["norm_mse"] * tot)
    return out


def summarize(res, P):
    GA, GB, GC = list(GROUPS)[0], list(GROUPS)[1], list(GROUPS)[-1]
    ro = res.get("rollout")
    if ro is not None and "K1" not in res:
        return (f"probe(z) {{a {res['probe_val_r2'][GA]:.2f} b {res['probe_val_r2'][GB]:.2f} "
                f"ang {res['probe_val_r2'][GC]:.2f}}} effrank {res['z_effrank']:.1f} encNoise {res['enc_noise_frac']:.3f}"
                " | ROLLOUT " + " ".join(
                    f"h{k}: cr {ro[f'h{k}']['copy_ratio']:.2f} aR2 {ro[f'h{k}']['probe_pred'][GA]:.2f}"
                    f"(cp {ro[f'h{k}']['probe_copy'][GA]:.2f} shA {ro[f'h{k}']['probe_pred_shufA'][GA]:.2f}) "
                    f"bR2 {ro[f'h{k}']['probe_pred'][GB]:.2f} aS {ro[f'h{k}']['act_shuffle']:.2f}x cS {ro[f'h{k}']['ctx_shuffle']:.2f}x"
                    for k in (1, 3, 5)))
    rs = "" if ro is None else " | ROLLOUT " + " ".join(
        f"h{k}:cr{ro[f'h{k}']['copy_ratio']:.2f}/aR2 {ro[f'h{k}']['probe_pred'][GA]:.2f}(cp {ro[f'h{k}']['probe_copy'][GA]:.2f})/aS{ro[f'h{k}']['act_shuffle']:.2f}x"
        for k in (1, 3, 5))
    return _summ(res, P) + rs


def _summ(res, P):
    GA, GB = list(GROUPS)[0], list(GROUPS)[1]
    K = "K1" if "K4" not in res else "K4"
    h = res[K][f"h{P}"]
    return (f"[{K} h{P}] dAgentR2 pred {h['delta_pred'][GA]:.3f} shufA {h['delta_shufA'][GA]:.3f} "
            f"true {h['delta_true'][GA]:.3f} dBlock pred {h['delta_pred'][GB]:.3f} true {h['delta_true'][GB]:.3f} | "
            f"agentR2 pred {h['probe_pred'][GA]:.3f} copy {h['probe_copy'][GA]:.3f} "
            f"shufA {h['probe_pred_shufA'][GA]:.3f} | blockR2 pred {h['probe_pred'][GB]:.3f} | "
            f"actShuf {h['act_shuffle']:.2f}x frShuf {h['frame_shuffle']:.2f}x copyRatio {h['copy_ratio']:.3f} | "
            f"probe(z) {res['probe_val_r2']} effrank {res['z_effrank']:.1f} encNoise {res['enc_noise_frac']:.3f}")


# ----------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--P", type=int, default=1)
    ap.add_argument("--depth_enc", type=int, default=8)
    ap.add_argument("--depth_pred", type=int, default=4)
    ap.add_argument("--target", default="grad", choices=["grad", "sg", "ema"])
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--sigreg", type=float, default=0.09)
    ap.add_argument("--sigreg_on", default="z", choices=["z", "trunk", "both", "vel", "lewm"])
    ap.add_argument("--K_enc", type=int, default=1, help="encoder Euler steps (train & eval)")
    ap.add_argument("--K_pred_eval", type=int, default=4)
    ap.add_argument("--enc_fm", type=float, default=0.0, help="encoder self-flow loss weight")
    ap.add_argument("--s_dist", default="uniform")
    ap.add_argument("--det", action="store_true", help="deterministic baseline (no noise, s=0)")
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--head", default="ln", choices=["ln", "bn", "bnz"])
    ap.add_argument("--gate_init", type=float, default=0.0)
    ap.add_argument("--seq", action="store_true", help="unified causal flow predictor (no mode/extra blocks)")
    ap.add_argument("--vnce_tau_lo", type=float, default=1.0,
                    help="seq: if <1, vnce history signal level ~ U(lo, 1) per token (else fixed tau_ctx)")
    ap.add_argument("--tau_ctx", type=float, default=0.9, help="seq: signal level of history at inference/vnce")
    ap.add_argument("--H", type=int, default=1, help="history latents for pred_ctx=z")
    ap.add_argument("--W", type=int, default=192)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--patch", type=int, default=14)
    ap.add_argument("--head_hidden", type=int, default=1024)
    ap.add_argument("--pred_ctx", default="frame", choices=["frame", "z"],
                    help="predictor conditioned on frame patches (shared trunk) or on latent z_t only")
    ap.add_argument("--pred_resid", action="store_true", help="predictor x-pred = sg(z_t) + delta")
    ap.add_argument("--fm_w", type=float, default=1.0)
    ap.add_argument("--fm_sg", action="store_true", help="stop-grad target in the FM loss only")
    ap.add_argument("--z_norm", action="store_true", help="latents on sphere radius sqrt(D)")
    ap.add_argument("--enc_noise", default="rand", choices=["rand", "zero"])
    # velocity-space anti-collapse (shared noise across the batch)
    ap.add_argument("--vnce", type=float, default=0.0, help="InfoNCE v_hat_i vs target velocity u_j")
    ap.add_argument("--vact", type=float, default=0.0, help="InfoNCE over same frame w/ other actions")
    ap.add_argument("--vact_m", type=int, default=4)
    ap.add_argument("--venc_same_seq_neg", action="store_true", help="(old behaviour) temporal neighbours as negatives")
    ap.add_argument("--lewm_fm", action="store_true",
                    help="FM-LeWM: shared noise eps_a for context, independent shared eps_b for targets")
    ap.add_argument("--vsr", type=float, default=0.0,
                    help="encoder velocity 'contrast' via SIGReg: 2-draw alignment + vsr_lambda*SIGReg spread")
    ap.add_argument("--vsr_lambda", type=float, default=0.09)
    ap.add_argument("--vsr_pred", type=float, default=0.0, help="SIGReg on predictor shared-noise outputs")
    ap.add_argument("--venc", type=float, default=0.0, help="encoder 2-noise-draw velocity NCE")
    ap.add_argument("--vrep_enc", type=float, default=0.0, help="repel encoder (pre-action) velocities")
    ap.add_argument("--vrep_pred", type=float, default=0.0, help="repel predicted (post-action) velocities")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--v_s", type=float, default=0.0, help="flow time of the shared-noise velocity branch")
    ap.add_argument("--nosave", action="store_true")
    ap.add_argument("--data", default="pusht", choices=["pusht", "pointmaze", "antmaze"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dev = "cuda"
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    assert args.H == 1 or args.pred_ctx == "z", "history > 1 only for latent-conditioned predictor"
    if args.data == "pusht":
        data = Data(args.H - 1 + args.P)
    else:
        from ogb_data import OGBData, NAMES
        data = OGBData(args.H - 1 + args.P, NAMES[args.data])
        assert data.A * FS == 10, "FMJEPA act_dim is FS*2"
        GROUPS.clear()
        GROUPS.update(data.groups)
    model = FMJEPA(P=args.P, depth_enc=args.depth_enc, depth_pred=args.depth_pred,
                   head=args.head, gate_init=args.gate_init, H=args.H, W=args.W, heads=args.heads,
                   patch=args.patch, head_hidden=args.head_hidden, seq=args.seq).to(dev)
    model.z_norm = args.z_norm
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  "
          f"train starts {len(data.train_starts)} val {len(data.val_starts)}", flush=True)
    ema = None
    if args.target == "ema":
        ema = copy.deepcopy(model).requires_grad_(False)
    sigreg = SIGReg(knots=17, num_proj=1024).to(dev)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "pos" in n or "emb" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95), fused=True)

    def lr_at(it):
        if it < args.warmup:
            return args.lr * (it + 1) / args.warmup
        p = (it - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * p))

    log = open(out / "log.jsonl", "w")
    it_data = data.loader(args.bs, args.seed)
    P, D, B, H = args.P, model.D, args.bs, args.H
    T = H + P
    t0 = time.time()
    for it in range(args.steps):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(it)
        pix, act = next(it_data)
        img = to_img(pix.flatten(0, 1), dev)
        act = act.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = model.frame_feats(img)
            noise_e = torch.zeros(B * T, 1, D, device=dev) if (args.det or args.enc_noise == "zero") else \
                torch.randn(B * T, 1, D, device=dev)
            z_all = None if args.lewm_fm else model.encode(feats, noise_e, args.K_enc).view(B, T, D)
            if args.lewm_fm:
                # one noise draw shared by the batch => the flow encoder is a deterministic map o -> z(o; eps)
                z_all = model.encode(feats, torch.randn(1, 1, D, device=dev).expand(B * T, 1, D),
                                     args.K_enc).view(B, T, D)
                tf = [f.view(B, T, *f.shape[1:])[:, H:].flatten(0, 1) for f in feats]
                z_tgt_b = model.encode(tf, torch.randn(1, 1, D, device=dev).expand(B * P, 1, D),
                                       args.K_enc).view(B, P, D)
            feats_t = [f.view(B, T, *f.shape[1:])[:, H - 1] for f in feats]
            a_full = act  # (B, T-1, A): action k leads from frame k to k+1
            hist_act, act = act[:, :H - 1], act[:, H - 1:]
            if args.seq:
                # diffusion forcing over the whole window: each frame token at its own signal level,
                # causal attention, all T predictions trained in parallel (LeWM-style teacher forcing)
                tau = sample_s(B * T, dev, args.s_dist).view(B, T)
                xs = (1 - tau)[..., None] * torch.randn(B, T, D, device=dev) + tau[..., None] * z_all.detach()
                sbase = torch.cat([torch.zeros_like(z_all[:, :1]), z_all[:, :-1]], 1).detach() \
                    if args.pred_resid else None
                zhat = model.seq_net(xs, tau, a_full, sbase)
                tall = z_all.detach() if (args.fm_sg or args.target == 'sg') else z_all
                pred_loss = (zhat.float() - tall.float()).pow(2).mean()
                tgt = z_all[:, H:] if args.target == 'grad' else z_all[:, H:].detach()
                base = pfeats = trunk_h = None
            else:
                if args.lewm_fm:
                    tgt = z_tgt_b  # independent draw eps_b, with gradient (LeWM-style)
                elif args.target == "grad":
                    tgt = z_all[:, H:]
                elif args.target == "sg":
                    tgt = z_all[:, H:].detach()
                else:
                    with torch.no_grad():
                        fe = ema.frame_feats(to_img(pix[:, H:].flatten(0, 1), dev))
                        ne = torch.randn(B * P, 1, D, device=dev)
                        tgt = ema.encode(fe, ne, args.K_enc).view(B, P, D)
                if args.det:
                    s = torch.zeros(B, device=dev)
                    xs = torch.zeros(B, P, D, device=dev)
                else:
                    s = sample_s(B, dev, args.s_dist)
                    eps = torch.randn(B, P, D, device=dev)
                    xs = (1 - s)[:, None, None] * eps + s[:, None, None] * tgt.detach()
                base = z_all[:, H - 1:H].detach().expand(B, P, D) if args.pred_resid else None
                pfeats = model.zctx_feats(z_all[:, :H], hist_act) if args.pred_ctx == "z" else feats_t
                zhat, trunk_h = model.pred_net(xs, s, pfeats, act, base=base)
                pred_loss = (zhat.float() - (tgt.detach() if args.fm_sg else tgt).float()).pow(2).mean()
            loss = args.fm_w * pred_loss
            enc_fm = torch.zeros((), device=dev)
            if args.enc_fm > 0:
                zt = z_all[:, H - 1:H].detach()
                s2 = sample_s(B, dev, args.s_dist)
                e2 = torch.randn_like(zt)
                x2 = (1 - s2)[:, None, None] * e2 + s2[:, None, None] * zt
                enc_fm = (model.enc_net(x2, s2, feats_t)[0].float() - zt.float()).pow(2).mean()
                loss = loss + args.enc_fm * enc_fm
            vl = {}
            # Velocity-space anti-collapse. One noise vector (and one time s0) shared by the whole
            # batch, so velocity differences across the batch come only from the conditioning.
            if args.vnce > 0 or args.vact > 0 or args.vrep_pred > 0 or args.vsr_pred > 0:
                s0 = args.v_s
                e0 = torch.randn(1, P, D, device=dev).expand(B, P, D)
                x0 = (1 - s0) * e0 + s0 * tgt.detach()  # = e0 at s0=0: no target leak
                s0v = torch.full((B,), s0, device=dev)
                if args.seq:
                    hz = z_all[:, :H].detach()
                    if args.vnce_tau_lo < 1:  # random history signal level: no exact value to key a shortcut on
                        tc = args.vnce_tau_lo + (1 - args.vnce_tau_lo) * torch.rand(B, H, device=dev)
                    else:
                        tc = torch.full((B, H), args.tau_ctx, device=dev)
                    ctx = tc[..., None] * hz + (1 - tc[..., None]) * torch.randn_like(hz)
                    stok = torch.cat([tc, s0v[:, None]], 1)
                    vb = torch.cat([torch.zeros_like(hz[:, :1]), hz], 1) if args.pred_resid else None
                    xh0 = model.seq_net(torch.cat([ctx, x0.to(ctx.dtype)], 1), stok, a_full, vb)[:, -1:]
                else:
                    xh0 = model.pred_net(x0, s0v, pfeats, act, base=base)[0]
                vh = ((xh0 - x0) / (1 - s0)).float()
                tg = tgt.float()
                x0f = x0.float()
                if args.vnce > 0:
                    # u_ij = velocity that carries x0_i to z_j; pull v_hat_i to u_ii, push from u_ij
                    loss_n = 0
                    for k in range(P):
                        # u_ij = (z_j - x0_i)/(1-s0)  =>  v_hat_i - u_ij = (x_hat_i - z_j)/(1-s0)
                        xh = vh[:, k] * (1 - s0) + x0f[:, k]
                        lg = -sqdist(xh, tg[:, k]) / (args.tau * D)
                        loss_n = loss_n + F.cross_entropy(lg, torch.arange(B, device=dev))
                    vl["vnce"] = loss_n / P
                if args.vrep_pred > 0:
                    vl["vrep_pred"] = var_hinge(vh.reshape(B, -1))
                if args.vact > 0:
                    cands = [vh]
                    for m in range(args.vact_m):
                        pa = act[torch.randperm(B, device=dev)]
                        cands.append(((model.pred_net(x0, s0v, pfeats, pa, base=base)[0] - x0) / (1 - s0)).float())
                    c = torch.stack(cands, 2)  # (B, P, M+1, D)
                    u = ((tg - x0f) / (1 - s0))[:, :, None]
                    lg = -(c - u).pow(2).sum(-1) * (1 - s0) ** 2 / (args.tau * D)
                    vl["vact"] = F.cross_entropy(lg.reshape(B * P, -1),
                                                 torch.zeros(B * P, dtype=torch.long, device=dev))
            if args.venc > 0:
                # encoder (pre-action) velocity contrast across two shared noise draws:
                # same frame / different noise = positive, other frames = negatives.
                # velocity carrying ea to zb_j is zb_j - ea, so ||va_i - u_ij|| = ||za_i - zb_j||.
                NB = B * T
                ea = torch.randn(1, 1, D, device=dev).expand(NB, 1, D)
                eb = torch.randn(1, 1, D, device=dev).expand(NB, 1, D)
                za = model.encode(feats, ea, args.K_enc).float()[:, 0]
                zb = model.encode(feats, eb, args.K_enc).float()[:, 0]
                idx = torch.randperm(NB, device=dev)[:min(NB, 256)]
                za, zb = za[idx], zb[idx]
                lg = -sqdist(za, zb) / (args.tau * D)
                if not args.venc_same_seq_neg:
                    # frames from the same sequence (temporal neighbours) are not negatives:
                    # pushing z_t away from z_{t+1} makes the latent jumpy and unpredictable
                    sid = idx // T
                    same = (sid[:, None] == sid[None]) & ~torch.eye(len(idx), dtype=torch.bool, device=dev)
                    lg = lg.masked_fill(same, float("-inf"))
                lab = torch.arange(len(za), device=dev)
                vl["venc"] = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
            if args.vsr > 0:
                # InfoNCE = alignment + uniformity; here uniformity is replaced by SIGReg.
                # Shared noise per draw: a noise-passthrough encoder gives identical outputs across the
                # batch (SIGReg >> 0); the 2-draw alignment makes the latent noise-invariant.
                NB = B * T
                ea = torch.randn(1, 1, D, device=dev).expand(NB, 1, D)
                eb = torch.randn(1, 1, D, device=dev).expand(NB, 1, D)
                za = model.encode(feats, ea, args.K_enc).float()[:, 0]
                zb = model.encode(feats, eb, args.K_enc).float()[:, 0]
                with torch.autocast("cuda", enabled=False):
                    vl["vsr"] = (za - zb).pow(2).mean() + args.vsr_lambda * 0.5 * (sigreg(za[None]) + sigreg(zb[None]))
            if args.vsr_pred > 0:
                with torch.autocast("cuda", enabled=False):
                    vl["vsr_pred"] = sigreg((vh * (1 - s0) + x0f)[:, 0][None])
            if args.vrep_enc > 0:
                # pre-action velocities: encoder field at s=0 from a shared noise vector
                ee = torch.randn(1, 1, D, device=dev).expand(B * T, 1, D)
                ve = (model.enc_net(ee, torch.zeros(B * T, device=dev), feats)[0] - ee).float()[:, 0]
                vl["vrep_enc"] = var_hinge(ve)
            for k_, v_ in vl.items():
                loss = loss + getattr(args, k_) * v_
        sr = torch.zeros((), device=dev)
        if args.sigreg > 0:
            if args.sigreg_on == "lewm":
                # LeWM's SIGReg on (T, B, D) embeddings: context frames (eps_a) + targets (eps_b)
                sr = sr + sigreg(torch.cat([z_all[:, :H], tgt], 1).float().transpose(0, 1))
            if args.sigreg_on in ("z", "both"):
                sr = sr + sigreg(z_all.float().transpose(0, 1))
            if args.sigreg_on in ("trunk", "both"):
                sr = sr + sigreg(trunk_h.float().transpose(0, 1))
            if args.sigreg_on == "vel":
                # SIGReg on the flow itself: velocities at s=0 from ONE noise vector shared by the
                # batch, so differences come only from conditioning (noise passthrough -> constant
                # velocities -> penalised). Encoder field (pre-action) and predictor field (post-action).
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ee = torch.randn(1, 1, D, device=dev).expand(B * T, 1, D)
                    ve = (model.enc_net(ee, torch.zeros(B * T, device=dev), feats)[0] - ee).float()[:, 0]
                    ep = torch.randn(1, P, D, device=dev).expand(B, P, D)
                    vp = (model.pred_net(ep, torch.zeros(B, device=dev), pfeats, act, base=base)[0] - ep).float()
                sr = sr + sigreg(ve[None]) + sigreg(vp.transpose(0, 1))
            loss = loss + args.sigreg * sr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - args.ema)
        if it % 100 == 0 or it == args.steps - 1:
            zt = z_all[:, H - 1].detach().float()
            rec = {"it": it, "loss": loss.item(), "pred": pred_loss.detach().item(), "sigreg": float(sr),
                   "enc_fm": float(enc_fm), "z_std": float(zt.std(0).mean()), "gn": float(gn),
                   "tgt_var": float(tgt.detach().float().var(0).mean()),
                   "lr": lr_at(it), "sec": time.time() - t0, **{k: float(v) for k, v in vl.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if args.eval_every and it > 0 and it % args.eval_every == 0:
            res = evaluate(model, data, args, dev)
            print(f"EVAL it {it}: " + summarize(res, P), flush=True)
            log.write(json.dumps({"it": it, "eval": res}) + "\n")
    train_sec = time.time() - t0
    res = evaluate(model, data, args, dev)
    # saved after evaluate so the BN running stats are the recalibrated ones
    if not args.nosave:
        ck = Path.home() / ".stable_worldmodel/fmjepa_ckpt"
        ck.mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args)}, ck / f"{args.name}.pt")
    res["train_sec"] = train_sec
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 1024 ** 3
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print("FINAL " + summarize(res, P), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
