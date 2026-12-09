"""Teleport: why branching collapses onto the sealed (1,7) exit with longer training (analysis only, no training).

The lambda-0.02 seq-flow / DF models branch over the three exits at epoch 2 and put ~all samples on (1,7) by epoch 10,
on training windows as much as on VAL (job baratie), so it is not over-fitting. This script measures, for ONE checkpoint
per call, the quantities that separate the candidate explanations:

  geometry   the encoder's latents of the predicted (post-jump) frame of every TRAIN jump window, grouped by the true
             exit: exit centroids mu_e, within-exit spread, distances between centroids, measured against (a) the
             within-exit spread, (b) the overall spread of latents (8000 random training frames), (c) the flow's noise
             scale sqrt(2D) (distance between two N(0, I) draws), (d) an ordinary one-step move; where the exit
             differences sit in the spectrum of all latents; and whether landing frames are encoded differently from
             ordinary frames at the same exit (the encoder sees one frame, so it should not be able to tell).
  belief     the predictor's x-prediction at pure noise (s = 0), averaged over noise draws, i.e. its estimate of
             E[z_next | history]; written as an affine mix of the three exit centroids -> the outcome weights the
             model implicitly believes (truth ~1/3 each). LeWM: its single prediction, the same way.
  sampling   K = 4 (as trained / planned), 16 (the branching evaluation), 64 Euler steps, M samples per window, the
             same update as the model's sampler. Exits by the model's own RBF position probe (as the branching
             evaluation: valid = within 2 units of an exit) and by nearest centroid in latent space. Along each
             trajectory: the exit the x-prediction points at per step (-> the step where a sample commits) and its
             centroid weights, next to the ideal posterior over exits at the same noisy state.
  ideal      a sampler with the EXACT denoiser for the empirical distribution of landing latents (all TRAIN jump
             windows pooled; the exit is chosen uniformly at random regardless of history, so pooling is the right
             conditional at the exit level), run with the same noise and steps on the model's own latents. If it
             still covers the exits while the model does not, the flow head lost the modes; if it collapses too, the
             geometry (the encoder) causes it.
  pull       the flow loss as trained (x-prediction, path point x_s = (1-s) eps + s z, gradient into the target z,
             none through x_s) at fixed noise levels s and at the training distribution of s (logit-normal, mean
             -0.5): the per-window loss next to the loss of the exact denoiser (leave-one-out: the irreducible part),
             and the direction the loss moves each landing latent z (toward x_hat - z): its components toward the
             other exits' centroids, toward the mean of the three, and toward its own exit's centroid, per exit.
             Ordinary (no-jump) windows for reference. LeWM: the same decomposition of its MSE pull (pred - z).

Windows: TRAIN jump windows in LeWM's training split (fmjepa/probe_eval_teleport.py jump_windows; the predicted frame
lies 2 rows after the landing), all of them for the geometry and the exact denoiser, N_WIN (1024, the train-window
diagnostic's seed) for sampling and the loss. Post-jump actions of the last block masked (the primary setting).
usage: teleport_dynamics.py OUT_DIR SPEC        SPEC as probe_eval_teleport.py (run name, or lewm:<run>@<epoch>)
  env: N_WIN (1024) M (16) N_ORD (1024)
Writes OUT_DIR/<name>.json; a section that fails records its traceback under "errors" and the rest still runs.
"""
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
import probe_eval_teleport as pe  # noqa: E402  (KRR, LeWMOwn, Ours, encode_rows, jump_windows, EXIT_XY, VALID_R)
from lewm_data import FS  # noqa: E402
from lewm_fm import hist_ctx  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402

DEV, AMP, H = pe.DEV, pe.AMP, pe.H
N_WIN, M, N_ORD = (int(os.environ.get(k, d)) for k, d in (("N_WIN", 1024), ("M", 16), ("N_ORD", 1024)))
KS = (4, 16, 64)
S_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
STEPS_PER_EPOCH = 13303
F64 = torch.float64


def fl(x):
    return [float(v) for v in (x.tolist() if torch.is_tensor(x) else x)]


def clean(o):  # NaN / inf -> null, so the JSON stays standard (jq, other readers)
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


# ------------------------------------------------------------------------------------------------------------- data
def setup():
    data = LeWMTeleport(H, workers=0)
    with h5py.File(data.ds.h5_path, "r") as f:
        src = {k: f[k][:] for k in ("state", "action", "teleport", "episode_idx")}
    xy = src["state"][:, :2].astype(np.float64)
    tele, ep = src["teleport"].astype(bool), src["episode_idx"]
    wins_all = np.intersect1d(pe.jump_windows(src), data.train_starts)  # every TRAIN jump window (training split)
    wins = wins_all
    if len(wins_all) > N_WIN:  # the train-window diagnostic's subset (probe_eval_teleport.py WINDOWS=train)
        wins = np.sort(np.random.default_rng(2).choice(wins_all, N_WIN, replace=False))
    widx = np.searchsorted(wins_all, wins)  # position of each sampled window in wins_all (leave-one-out)
    near_exit = lambda rows: np.linalg.norm(xy[rows][:, None] - pe.EXIT_XY[None], axis=-1).argmin(1)
    lab_all = near_exit(wins_all + 3 * FS)
    rng = np.random.default_rng(4)
    cand = rng.choice(data.train_starts, min(len(data.train_starts), 8 * N_ORD), replace=False)
    ok = [r for r in cand if r + 3 * FS < len(ep) and ep[r] == ep[r + 3 * FS] and not tele[r:r + 3 * FS].any()]
    ords = np.sort(np.array(ok[:N_ORD], dtype=np.int64))
    # ordinary frames at the exits: within the radius that holds 95% of that exit's predicted (post-jump) frames,
    # and not within 20 rows after a landing
    after = np.zeros(len(ep), bool)
    for tj in np.flatnonzero(tele):
        after[tj + 1:tj + 21] = True
    d_lab = np.linalg.norm(xy[wins_all + 3 * FS] - pe.EXIT_XY[lab_all], axis=1)
    exit_rows, radius = {}, []
    for e in range(3):
        r95 = max(float(np.percentile(d_lab[lab_all == e], 95)), 0.5)
        radius.append(r95)
        pool = np.flatnonzero((np.linalg.norm(xy - pe.EXIT_XY[e], axis=1) <= r95) & ~after)
        exit_rows[e] = np.sort(rng.choice(pool, min(512, len(pool)), replace=False)) if len(pool) else pool
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, pe.N_FIT, replace=False))  # as the probes
    act_mu, act_sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    facts = {"n_jump_windows_train_split": int(len(wins_all)), "n_windows_sampled": int(len(wins)),
             "true_exit_counts_all": np.bincount(lab_all, minlength=3).tolist(),
             "true_exit_counts_sampled": np.bincount(lab_all[widx], minlength=3).tolist(),
             "n_ordinary_windows": int(len(ords)), "exit_frame_radius": radius,
             "n_ordinary_exit_frames": [int(len(exit_rows[e])) for e in range(3)],
             "train_rows_within_3_of_exit": [int((np.linalg.norm(xy - pe.EXIT_XY[e], axis=1) <= 3.0).sum())
                                             for e in range(3)],
             "train_rows": int(len(ep))}
    return dict(data=data, src=src, xy=xy, wins_all=wins_all, wins=wins, widx=widx, lab_all=lab_all, ords=ords,
                exit_rows=exit_rows, fit_rows=fit_rows, act_mu=act_mu, act_sd=act_sd, facts=facts,
                px=data._h5()["pixels"])


def window_act(S, wins, mask):
    arows = wins[:, None, None] + FS * np.arange(H)[None, :, None] + np.arange(FS)[None, None]
    act = (S["src"]["action"][arows] - S["act_mu"]) / S["act_sd"]  # (W, H, FS, 2)
    if mask:  # post-jump actions of the last block (rows after the jump at r+12) -> 0, as the branching evaluation
        act[:, -1, 3:] = 0.0
    return torch.from_numpy(np.nan_to_num(act.reshape(len(wins), H, FS * 2)).astype(np.float32)).to(DEV)


def window_emb(model, S, wins):
    rows = (wins[:, None] + FS * np.arange(H + 1)[None]).reshape(-1)
    return pe.encode_rows(model, S["px"], rows).view(len(wins), H + 1, -1)  # float64: 3 history frames + target


# -------------------------------------------------------------------------------------------------- model pieces
@torch.no_grad()
def head_ctx(m, emb, act):
    """conditioning of the predictor's flow head for the last position of each window, exactly as LeWMFM.predict"""
    with torch.autocast(**AMP):
        zin = m.hist_in(emb)
        c = m.pred_cond(zin, act)
        ctx, mask = hist_ctx(m.ctx_tokens(zin, act), m.H)
    B, T, _ = emb.shape
    L = ctx.shape[1]
    return c[:, -1].contiguous(), ctx.view(B, T, L, -1)[:, -1].contiguous(), mask.view(B, T, L)[:, -1].contiguous()


@torch.no_grad()
def xpred(m, x, s, c, ctx, mask, bs=8192):
    out = []
    for i in range(0, len(x), bs):
        sl = slice(i, i + bs)
        sv = s[sl] if torch.is_tensor(s) else torch.full((len(x[sl]),), float(s), device=DEV)
        with torch.autocast(**AMP):
            # x in the conditioning's dtype, as LeWMFM.predict does (noise.to(c.dtype))
            out.append(m.pred_flow(x[sl].to(c.dtype), sv.float(), c[sl], ctx[sl], mask[sl]).to(F64))
    return torch.cat(out)


class Geo:
    """exit centroids and the tools that use them"""

    def __init__(self, Zall, lab):
        self.Z, self.lab = Zall, torch.from_numpy(lab).to(DEV)
        self.mu = torch.stack([Zall[self.lab == e].mean(0) for e in range(3)])
        self.mubar = self.mu.mean(0)
        A = (self.mu[1:] - self.mu[0]).T  # (D, 2)
        self.Ap, self.A = torch.linalg.pinv(A), A

    def bary(self, P):
        """affine weights (sum 1) of the closest point to P in the plane of the three centroids, and the residual"""
        sol = self.Ap @ (P - self.mu[0]).T  # (2, N)
        w = torch.cat([1 - sol.sum(0, keepdim=True), sol], 0).T
        res = (P - (self.mu[0] + (self.A @ sol).T)).norm(dim=1)
        return w, res

    def nearest(self, P):
        return torch.cdist(P, self.mu).argmin(1)

    def ideal(self, x, s, excl=None, bs=4096):
        """exact x-prediction E[z | x_s = x] under the empirical landing distribution (x_s = (1-s) eps + s z), and the
        posterior over exits; excl (N,) = index into Z to leave out (the window's own target)"""
        xh, post = [], []
        zz = (self.Z ** 2).sum(1)
        for i in range(0, len(x), bs):
            xb = x[i:i + bs]
            lw = -((xb ** 2).sum(1, keepdim=True) - 2 * s * xb @ self.Z.T + s * s * zz[None]) / (2 * (1 - s) ** 2)
            if excl is not None:
                lw[torch.arange(len(xb), device=DEV), excl[i:i + bs]] = -math.inf
            w = torch.softmax(lw, 1)
            xh.append(w @ self.Z)
            post.append(torch.stack([w[:, self.lab == e].sum(1) for e in range(3)], 1))
        return torch.cat(xh), torch.cat(post)


def probe_exits(probe, P, n_s):
    """probe-decoded exits as the branching evaluation: valid within VALID_R of an exit; per-window coverage"""
    dec = torch.cat([probe.predict(P[i:i + 8192]) for i in range(0, len(P), 8192)]).cpu().numpy()
    d_ex = np.linalg.norm(dec[:, None] - pe.EXIT_XY[None], axis=-1)
    hit = np.where(d_ex.min(-1) <= pe.VALID_R, d_ex.argmin(-1), -1).reshape(-1, n_s)
    cover = np.array([len(set(h[h >= 0])) for h in hit])
    v = hit[hit >= 0]
    return {"valid": float((hit >= 0).mean()), "windows_2plus_exits": float((cover >= 2).mean()),
            "coverage_mean": float(cover.mean()),
            "exit_share_of_valid": [float((v == e).mean()) if len(v) else 0.0 for e in range(3)]}


def latent_exits(geo, P, n_s, rad):
    """nearest exit centroid in latent space; 'near' = within that exit's 95% radius of true landing latents"""
    nn = geo.nearest(P)
    dist = (P - geo.mu[nn]).norm(dim=1)
    near = (dist <= rad[nn]).cpu().numpy()
    nn = nn.cpu().numpy()
    hit = np.where(near, nn, -1).reshape(-1, n_s)
    cover = np.array([len(set(h[h >= 0])) for h in hit])
    return {"share_nearest": [float((nn == e).mean()) for e in range(3)], "near": float(near.mean()),
            "share_of_near": [float((nn[near] == e).mean()) if near.any() else 0.0 for e in range(3)],
            "windows_2plus_near": float((cover >= 2).mean())}


def pull_parts(geo, g, z, lab):
    """components of the update direction g = x_hat - z of each landing latent z (exit lab): toward each other exit's
    centroid (unit vector mu_j - mu_e), toward the mean of the three centroids, toward its own centroid; per exit"""
    out = {}
    lab_t = torch.from_numpy(lab).to(DEV)
    for e in range(3):
        sel = lab_t == e
        if not sel.any():
            continue
        ge, ze = g[sel], z[sel]
        tow = {}
        for j in range(3):
            if j != e:
                u = geo.mu[j] - geo.mu[e]
                tow[str(j)] = float((ge @ (u / u.norm())).mean())
        um = geo.mubar - geo.mu[e]
        own = geo.mu[e] - ze
        out[str(e)] = {"toward_exit": tow, "toward_others_mean": float(np.mean(list(tow.values()))),
                       "toward_mean": float((ge @ (um / um.norm())).mean()),
                       "toward_own": float(((ge * own).sum(1) / own.norm(dim=1).clamp_min(1e-9)).mean()),
                       "norm": float(ge.norm(dim=1).mean()), "n": int(sel.sum())}
    vals = [v["toward_others_mean"] for v in out.values()]
    out["all_toward_others"] = float(np.mean(vals)) if vals else float("nan")
    return out


# ---------------------------------------------------------------------------------------------------- sections
def geometry(model, S, res):
    Zall = pe.encode_rows(model, S["px"], S["wins_all"] + 3 * FS)  # (n, D) float64
    geo = Geo(Zall, S["lab_all"])
    D = Zall.shape[1]
    G = pe.encode_rows(model, S["px"], S["fit_rows"])
    Gc = G - G.mean(0)
    cov = Gc.T @ Gc / (len(G) - 1)
    ev, evec = torch.linalg.eigh(cov)
    ev, evec = ev.flip(0).clamp_min(0), evec.flip(1)
    p = ev / ev.sum()
    eff_rank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
    glob_rms = float(Gc.norm(dim=1).pow(2).mean().sqrt())
    covr = cov + 1e-4 * float(ev.sum()) / D * torch.eye(D, device=DEV, dtype=F64)
    cinv = torch.linalg.inv(covr)
    lab = geo.lab
    sig = [float((Zall[lab == e] - geo.mu[e]).norm(dim=1).pow(2).mean().sqrt()) for e in range(3)]
    rad = torch.tensor([float(torch.quantile((Zall[lab == e] - geo.mu[e]).norm(dim=1), 0.95)) for e in range(3)],
                       device=DEV, dtype=F64)
    pairs = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        dl = geo.mu[i] - geo.mu[j]
        d = float(dl.norm())
        u = dl / dl.norm()
        coef = evec.T @ dl
        pairs[f"{i}-{j}"] = {"dist": d, "dist_over_within": d / (0.5 * (sig[i] + sig[j])),
                             "dist_over_global_rms": d / glob_rms, "dist_over_noise": d / math.sqrt(2 * D),
                             "mahalanobis": float((dl @ cinv @ dl).sqrt()),
                             "dist_over_std_along": d / float((u @ cov @ u).clamp_min(1e-12).sqrt()),
                             "energy_top10_pcs": float(coef[:10].pow(2).sum() / coef.pow(2).sum()),
                             "energy_top50_pcs": float(coef[:50].pow(2).sum() / coef.pow(2).sum())}
    # ordinary one-step move and the jump's copy distance
    E_ord = window_emb(model, S, S["ords"])
    step = (E_ord[:, 3] - E_ord[:, 2]).norm(dim=1)
    Ejw = window_emb(model, S, S["wins"])
    jump_copy = (Ejw[:, 3] - Ejw[:, 2]).norm(dim=1)
    # landing frames vs ordinary frames at the same exit
    # (added while job drum-island ran: do landing frames sit closer to the OTHER exits than ordinary frames at the same
    # place do? Ordinary frames are held by ordinary transitions; only landing frames get the jump's pull)
    gap, nus = {}, {}
    for e in range(3):
        rows = S["exit_rows"][e]
        if len(rows):
            nu = pe.encode_rows(model, S["px"], rows).mean(0)
            nus[e] = nu
            oth = [j for j in range(3) if j != e]
            gap[str(e)] = {"dist": float((nu - geo.mu[e]).norm()), "over_within": float((nu - geo.mu[e]).norm()) / sig[e],
                           "others": oth,
                           "landing_to_other_landing": [float((geo.mu[e] - geo.mu[j]).norm()) for j in oth],
                           "ordinary_to_other_landing": [float((nu - geo.mu[j]).norm()) for j in oth],
                           "shift_toward_other_landing": [float((geo.mu[e] - nu) @ ((geo.mu[j] - nu) / (geo.mu[j] - nu).norm()))
                                                          for j in oth],
                           "shift_toward_landing_mean": float((geo.mu[e] - nu) @ ((geo.mubar - nu) / (geo.mubar - nu).norm()))}
    gap["ordinary_pairs"] = {f"{i}-{j}": float((nus[i] - nus[j]).norm()) for i, j in ((0, 1), (0, 2), (1, 2))
                             if i in nus and j in nus}
    res["geometry"] = {
        "D": D, "global_rms": glob_rms, "eff_rank_global": eff_rank, "noise_scale_sqrt2D": math.sqrt(2 * D),
        "within_exit_rms": sig, "within_exit_r95": fl(rad), "centroid_to_mean": fl((geo.mu - geo.mubar).norm(dim=1)),
        "mean_to_global_mean": float((geo.mubar - G.mean(0)).norm()),
        "centroid_to_global_mean": fl((geo.mu - G.mean(0)).norm(dim=1)),
        "pairs": pairs, "pair_dist_over_within_mean": float(np.mean([v["dist_over_within"] for v in pairs.values()])),
        "pair_dist_over_noise_mean": float(np.mean([v["dist_over_noise"] for v in pairs.values()])),
        "pair_dist_over_global_mean": float(np.mean([v["dist_over_global_rms"] for v in pairs.values()])),
        "step_median": float(step.median()), "jump_copy_median": float(jump_copy.median()),
        "pair_dist_over_step_mean": float(np.mean([v["dist"] for v in pairs.values()])) / float(step.median()),
        "landing_vs_ordinary_at_exit": gap,
        "top_eigs_frac": fl(p[:10])}
    # ideal (exact-denoiser) belief at s = 0 = the pooled mean; its centroid weights (sanity: ~ the exit shares)
    w0, _ = geo.bary(Zall.mean(0, keepdim=True))
    res["geometry"]["pooled_mean_weights"] = fl(w0[0])
    return geo, G, Ejw, E_ord, rad


def fit_probe(model, S, G):
    Y = torch.from_numpy(S["xy"][S["fit_rows"]]).to(DEV)
    return pe.KRR().fit(G, Y, np.random.default_rng(1))


def lewm_sections(model, S, geo, probe, Ejw, E_ord, rad, res):
    lab_w = S["lab_all"][S["widx"]]
    act = window_act(S, S["wins"], True)
    with torch.no_grad(), torch.autocast(**AMP):
        P = model.step(Ejw[:, :H].float(), act, None).to(F64)
    w, resid = geo.bary(P)
    res["belief"] = {"weights_mean": fl(w.mean(0)), "residual_over_pair_dist": float(resid.mean()) / float(
        torch.pdist(geo.mu).mean()), "nearest_share": fl(torch.bincount(geo.nearest(P), minlength=3).double() / len(P))}
    res["prediction_exits"] = {"probe": probe_exits(probe, P, 1), "latent": latent_exits(geo, P, 1, rad)}
    z = Ejw[:, H]
    res["pull_lewm"] = pull_parts(geo, P - z, z, lab_w)
    res["loss_lewm"] = {"jump": float(((P - z) ** 2).mean()), "copy_jump": float(((Ejw[:, H - 1] - z) ** 2).mean())}
    act_o = window_act(S, S["ords"], False)
    with torch.no_grad(), torch.autocast(**AMP):
        Po = model.step(E_ord[:, :H].float(), act_o, None).to(F64)
    res["loss_lewm"]["ordinary"] = float(((Po - E_ord[:, H]) ** 2).mean())


def belief_and_sampling(m, S, geo, probe, Ejw, rad, res):
    lab_w = S["lab_all"][S["widx"]]
    W = len(S["wins"])
    act = window_act(S, S["wins"], True)
    c, ctx, mask = head_ctx(m, Ejw[:, :H].float(), act)
    rep = lambda t: t.repeat_interleave(M, 0)
    cM, ctxM, maskM = rep(c), rep(ctx), rep(mask)
    D = Ejw.shape[-1]
    g = torch.Generator(device=DEV).manual_seed(7)
    noise = torch.randn(W * M, D, device=DEV, generator=g, dtype=torch.float32).to(F64)
    # belief at s = 0: x-prediction from pure noise, per window averaged over the M draws
    x0 = xpred(m, noise, 0.0, cM, ctxM, maskM).view(W, M, D)
    b = x0.mean(1)
    w, resid = geo.bary(b)
    wsel = {str(e): fl(w[torch.from_numpy(lab_w == e).to(DEV)].mean(0)) for e in range(3)}
    res["belief"] = {"weights_mean": fl(w.mean(0)), "weights_by_true_exit": wsel,
                     "residual_over_pair_dist": float(resid.mean()) / float(torch.pdist(geo.mu).mean()),
                     "nearest_share": fl(torch.bincount(geo.nearest(b), minlength=3).double() / W),
                     "spread_over_noise_draws": float((x0 - b[:, None]).norm(dim=-1).pow(2).mean().sqrt()),
                     "dist_to_centroids": fl((b[:, None] - geo.mu[None]).norm(dim=-1).mean(0)),
                     "ideal_dist_to_centroids": fl((geo.Z.mean(0)[None] - geo.mu).norm(dim=-1))}
    res["sampling"], res["ideal_sampler"] = {}, {}
    for K in KS:
        x = noise.clone()
        xi = noise.clone()
        near_steps, bel_model, bel_ideal_x, post_ideal, bel_ideal_path = [], [], [], [], []
        for i in range(K):
            s = i / K
            xh = xpred(m, x, s, cM, ctxM, maskM)
            near_steps.append(geo.nearest(xh))
            bel_model.append(fl(geo.bary(xh)[0].mean(0)))
            xh_id, post = geo.ideal(x, s)  # the exact denoiser at the model's own state
            bel_ideal_x.append(fl(geo.bary(xh_id)[0].mean(0)))
            post_ideal.append(fl(post.mean(0)))
            x = x + (xh - x) / (1.0 - s) * (1.0 / K)
            xh2, _ = geo.ideal(xi, s)  # the exact-denoiser sampler, same noise and steps
            bel_ideal_path.append(fl(geo.bary(xh2)[0].mean(0)))
            xi = xi + (xh2 - xi) / (1.0 - s) * (1.0 / K)
        final = geo.nearest(x)
        agree = (torch.stack(near_steps) == final[None]).int()  # (K, N)
        tail = agree.flip(0).cumprod(0).flip(0)  # 1 where every later step agrees with the final exit
        commit = (K - tail.sum(0)).float() / K  # s at which the sample's exit is settled (1 = only at the end)
        hist = torch.histc(commit, bins=10, min=0.0, max=1.0)
        res["sampling"][str(K)] = {
            "probe": probe_exits(probe, x, M), "latent": latent_exits(geo, x, M, rad),
            "commit_s_mean": float(commit.mean()), "commit_s_hist10": fl(hist / hist.sum()),
            "commit_at_first_step": float((commit == 0).float().mean()),
            "belief_model_per_step": bel_model, "belief_ideal_at_model_state_per_step": bel_ideal_x,
            "ideal_posterior_at_model_state_per_step": post_ideal,
            "spread_final": float((x.view(W, M, D) - x.view(W, M, D).mean(1, keepdim=True)).norm(dim=-1).mean())}
        res["ideal_sampler"][str(K)] = {"probe": probe_exits(probe, xi, M), "latent": latent_exits(geo, xi, M, rad),
                                        "belief_per_step": bel_ideal_path}
        print(f"  K={K:2d}: model share(1,7)|valid {res['sampling'][str(K)]['probe']['exit_share_of_valid'][0]:.2f} "
              f"2+ {res['sampling'][str(K)]['probe']['windows_2plus_exits']:.2f} | ideal sampler share(1,7) "
              f"{res['ideal_sampler'][str(K)]['probe']['exit_share_of_valid'][0]:.2f} 2+ "
              f"{res['ideal_sampler'][str(K)]['probe']['windows_2plus_exits']:.2f} | commit s {commit.mean():.2f}",
              flush=True)


def loss_and_pull(m, S, geo, Ejw, E_ord, res):
    lab_w = S["lab_all"][S["widx"]]
    W, D = len(S["wins"]), Ejw.shape[-1]
    c, ctx, mask = head_ctx(m, Ejw[:, :H].float(), window_act(S, S["wins"], True))
    co, ctxo, masko = head_ctx(m, E_ord[:, :H].float(), window_act(S, S["ords"], False))
    z, zo = Ejw[:, H], E_ord[:, H]
    excl = torch.from_numpy(S["widx"]).to(DEV)
    g = torch.Generator(device=DEV).manual_seed(9)
    per_s = []
    for s in S_GRID:
        eps = torch.randn(W, D, device=DEV, generator=g, dtype=torch.float32).to(F64)
        xs = (1 - s) * eps + s * z
        xh = xpred(m, xs, s, c, ctx, mask)
        xi, post = geo.ideal(xs, s, excl=excl)
        eo = torch.randn(len(zo), D, device=DEV, generator=g, dtype=torch.float32).to(F64)
        xho = xpred(m, (1 - s) * eo + s * zo, s, co, ctxo, masko)
        per_s.append({"s": s, "loss_jump": float(((xh - z) ** 2).mean()), "loss_ideal_jump": float(((xi - z) ** 2).mean()),
                      "loss_ordinary": float(((xho - zo) ** 2).mean()),
                      "xhat_vs_ideal": float(((xh - xi) ** 2).mean()),
                      "belief_model": fl(geo.bary(xh)[0].mean(0)), "belief_ideal": fl(geo.bary(xi)[0].mean(0)),
                      "pull": pull_parts(geo, xh - z, z, lab_w), "pull_ideal": pull_parts(geo, xi - z, z, lab_w),
                      "pull_norm_ordinary": float((xho - zo).norm(dim=1).mean())})
    # the training distribution of s (logit-normal, mean -0.5), 8 draws per window
    R = 8
    sv = torch.sigmoid(torch.randn(W * R, device=DEV, generator=g) - 0.5).to(F64)
    zr, lr = z.repeat_interleave(R, 0), np.repeat(lab_w, R)
    eps = torch.randn(W * R, D, device=DEV, generator=g, dtype=torch.float32).to(F64)
    xs = (1 - sv[:, None]) * eps + sv[:, None] * zr
    xh = xpred(m, xs, sv, c.repeat_interleave(R, 0), ctx.repeat_interleave(R, 0), mask.repeat_interleave(R, 0))
    res["loss_by_s"] = per_s
    res["train_weighted"] = {"loss_jump": float(((xh - zr) ** 2).mean()), "pull": pull_parts(geo, xh - zr, zr, lr)}
    print(f"  loss at jumps (train-weighted) {res['train_weighted']['loss_jump']:.4f} | pull toward other exits "
          f"{res['train_weighted']['pull']['all_toward_others']:.4f} (s=0: {per_s[0]['pull']['all_toward_others']:.4f})",
          flush=True)


def epoch_of(spec):
    if spec.startswith("lewm:"):
        return int(spec.split("@")[1]) if "@" in spec else 10
    st = re.findall(r"_step(\d+)$", spec)
    return round(int(st[0]) / STEPS_PER_EPOCH) if st else 10


def main():
    out_dir, spec = Path(sys.argv[1]), sys.argv[2]
    out_dir.mkdir(parents=True, exist_ok=True)
    name = spec.replace("lewm:", "").replace("@", "_ep")
    t0 = time.time()
    torch.manual_seed(0)
    S = setup()
    is_lewm = spec.startswith("lewm:")
    arm = "LeWM" if is_lewm else "DF seq-flow" if "dfseqflow" in spec else "seq-flow"
    res = {"model": spec, "arm": arm, "lambda": float(re.findall(r"lam([0-9.]+)", spec)[-1].rstrip(".")),
           "epoch": epoch_of(spec), "facts": S["facts"], "M": M, "Ks": list(KS), "errors": {}}
    print(f"{spec}: {arm} lambda {res['lambda']} epoch {res['epoch']} | {S['facts']}", flush=True)
    model = pe.LeWMOwn(spec.split(":", 1)[1]) if is_lewm else pe.Ours(spec, S["data"])
    res["checkpoint"] = model.ckpt
    geo = probe = Ejw = E_ord = rad = None
    try:
        geo, G, Ejw, E_ord, rad = geometry(model, S, res)
        g_ = res["geometry"]
        print(f"  geometry: exit separation / within {g_['pair_dist_over_within_mean']:.2f}, / global "
              f"{g_['pair_dist_over_global_mean']:.2f}, / noise {g_['pair_dist_over_noise_mean']:.3f}, / step "
              f"{g_['pair_dist_over_step_mean']:.1f} | eff rank {g_['eff_rank_global']:.0f}", flush=True)
        probe = fit_probe(model, S, G)
    except Exception:
        res["errors"]["geometry"] = traceback.format_exc()
        print(res["errors"]["geometry"], flush=True)
    sections = ([("lewm", lambda: lewm_sections(model, S, geo, probe, Ejw, E_ord, rad, res))] if is_lewm else
                [("belief_sampling", lambda: belief_and_sampling(model.m, S, geo, probe, Ejw, rad, res)),
                 ("loss_pull", lambda: loss_and_pull(model.m, S, geo, Ejw, E_ord, res))])
    if geo is not None:
        for sec, fn in sections:
            try:
                fn()
            except Exception:
                res["errors"][sec] = traceback.format_exc()
                print(res["errors"][sec], flush=True)
    if "belief" in res:
        print(f"  belief (weights on the exits of the mean prediction): {[round(v, 3) for v in res['belief']['weights_mean']]}",
              flush=True)
    res["sec"] = time.time() - t0
    (out_dir / f"{name}.json").write_text(json.dumps(clean(res), indent=1))
    print(f"{spec}: done in {res['sec']:.0f}s, errors: {list(res['errors']) or 'none'}", flush=True)
    sys.exit(1 if res["errors"] else 0)


if __name__ == "__main__":
    main()
