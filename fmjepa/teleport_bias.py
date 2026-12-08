"""Why the teleport predictors favour the sealed (1,7) exit (analysis only, no training; follows job drum-island).

drum-island found that every predictor (seq-flow, DF at lambda 0.02 and 0.16; LeWM) puts 0.6-0.87 of the weight of its
prediction on the (1,7) exit (truth 0.32) when the post-jump actions of the conditioning block are set to 0 ("masked",
the branching evaluation's primary setting). Candidate explanations tested here, per checkpoint, with the same noise
draws in every setting (so settings differ only by the actions):
  actions   the prediction under four action settings for the last block (5 actions; the jump is between its
            3rd and 4th row, so its last 2 actions come after landing):
              masked              post-jump actions = 0 (their normalised mean), as the branching evaluation
              shuffled_post_jump  post-jump actions taken from a random other jump window, a different donor for each
                                  of the M samples: the correct "future actions unknown" input (marginalises over them)
              true                the window's own actions (what training saw; they may reveal the exit)
              last_block_zero     all 5 actions of the last block = 0
            If the bias disappears with shuffled actions, it is an artefact of the zero input (e.g. near-zero actions
            are typical of agents trapped in the (1,7) room); if the true actions give the right exit per window, the
            model reads the exit from the post-landing actions.
  shrinkage where the masked / shuffled predicted mean b sits relative to the correct mean m* (the pooled landing
            latents), the centre of all latents g, the (1,7) centroid, and the last history latent: cosines and the
            fraction of the way from m* toward each, and a least-squares fit b ~ a1 m* + a2 g + a3 z_last.
  data      (once, "facts") post-jump and pre-jump action statistics per exit, where near-zero actions occur in the
            whole training set, and whether the exit depends on the teleport entrance (position before the jump on a
            4-unit grid; counts per entrance and a chi-square statistic).
usage: teleport_bias.py OUT_DIR facts | teleport_bias.py OUT_DIR SPEC | teleport_bias.py OUT_DIR table
  (SPEC as probe_eval_teleport.py; "table" writes v2/paper_data/teleport/bias_*.{csv,md} and
   paper/figs/v2/teleport/bias_actions.{pdf,png})
"""
import csv
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
import teleport_dynamics as td  # noqa: E402  (setup, geometry, head_ctx, xpred, Geo, fit_probe, clean, fl)
import probe_eval_teleport as pe  # noqa: E402
from lewm_data import FS  # noqa: E402

DEV, AMP, H, F64, M = td.DEV, td.AMP, td.H, td.F64, td.M
K = 16
EXITS = ("(1,7)", "(6,1)", "(6,10)")
VARIANTS = ("masked", "shuffled_post_jump", "true", "last_block_zero")
fl = td.fl


def norm_act(S, rows):
    return np.nan_to_num((S["src"]["action"][rows] - S["act_mu"]) / S["act_sd"])


# ----------------------------------------------------------------------------------------------------------- data
def facts(S):
    xy, lab, wins = S["xy"], S["lab_all"], S["wins_all"]
    tj = wins + 12  # the jump is between rows tj and tj + 1
    out = {}
    for name, offs in (("post_jump_actions", (1, 2)), ("pre_jump_actions", (-1, 0))):
        A = norm_act(S, tj[:, None] + np.array(offs)[None]).reshape(len(wins), 4)
        out[name] = {}
        for e in range(3):
            Ae = A[lab == e]
            mu = Ae.mean(0)
            cov = np.cov(Ae.T) + 1e-3 * np.eye(4)
            ll0 = -0.5 * (mu @ np.linalg.solve(cov, mu) + np.linalg.slogdet(cov)[1] + 4 * np.log(2 * np.pi))
            nrm = np.linalg.norm(Ae, axis=1)
            out[name][EXITS[e]] = {"n": int(len(Ae)), "mean": mu.tolist(), "mean_norm": float(nrm.mean()),
                                   "frac_norm_below_0.5": float((nrm < 0.5).mean()), "loglik_of_zero": float(ll0)}
    a_all = norm_act(S, np.arange(len(xy)))
    nrm = np.linalg.norm(a_all, axis=1)
    near = [np.linalg.norm(xy - pe.EXIT_XY[e], axis=1) <= 3.0 for e in range(3)]
    out["action_norm_all_rows"] = float(nrm.mean())
    out["action_norm_by_region"] = {EXITS[e]: float(nrm[near[e]].mean()) for e in range(3)}
    out["P(within 3 of exit)"] = {EXITS[e]: float(near[e].mean()) for e in range(3)}
    for thr in (0.25, 0.5):
        small = nrm < thr
        out[f"share_rows_action_norm_below_{thr}"] = float(small.mean())
        out[f"P(within 3 of exit | action norm < {thr})"] = {EXITS[e]: float(near[e][small].mean()) for e in range(3)}
    # is the DATA biased toward an exit? (the user, 2026-12-07) -- jumps, the windows the predictor trains on, and
    # what follows a landing
    tele, ep = S["src"]["teleport"].astype(bool), S["src"]["episode_idx"]
    alltj = np.flatnonzero(tele[:-1] & (ep[:-1] == ep[1:]))  # every within-episode jump in the TRAIN file
    lab_tj = np.linalg.norm(xy[alltj + 1][:, None] - pe.EXIT_XY[None], axis=-1).argmin(1)
    out["jumps_all_train_file"] = np.bincount(lab_tj, minlength=3).tolist()
    ends = np.r_[np.flatnonzero(ep[1:] != ep[:-1]), len(ep) - 1]  # last row of each episode
    ep_end = ends[np.searchsorted(ends, alltj)]
    out["rows_after_landing_to_episode_end_mean"] = {EXITS[e]: float((ep_end - alltj)[lab_tj == e].mean()) for e in range(3)}
    out["rows_after_landing_to_episode_end_total"] = {EXITS[e]: int((ep_end - alltj)[lab_tj == e].sum()) for e in range(3)}
    out["frac_jumps_followed_by_another_jump"] = {
        EXITS[e]: float(np.mean([tele[t + 1:ep_end_t].any() for t, ep_end_t in zip(alltj[lab_tj == e], ep_end[lab_tj == e])]))
        for e in range(3)}
    ts = S["data"].train_starts
    ts = ts[ts + 3 * FS < len(ep)]
    csum = np.concatenate([[0], np.cumsum(tele.astype(np.int64))])
    cross_last = csum[ts + 3 * FS] - csum[ts + 2 * FS] > 0  # the predicted step (frame r+10 -> r+15) crosses a jump
    any_jump = csum[ts + 3 * FS] - csum[ts] > 0
    lab_ts = np.linalg.norm(xy[ts + 3 * FS][:, None] - pe.EXIT_XY[None], axis=-1).argmin(1)
    near_t = [np.linalg.norm(xy[ts + 3 * FS] - pe.EXIT_XY[e], axis=1) <= 3.0 for e in range(3)]
    out["train_windows"] = {"n": int(len(ts)), "predicted_step_crosses_jump": int(cross_last.sum()),
                            "predicted_step_crosses_jump_by_exit": np.bincount(lab_ts[cross_last], minlength=3).tolist(),
                            "any_jump_in_window": int(any_jump.sum()),
                            "any_jump_in_window_by_exit": np.bincount(lab_ts[any_jump], minlength=3).tolist(),
                            "target_within_3_of_exit": [int(n.sum()) for n in near_t],
                            "target_within_3_of_exit_no_jump": [int((n & ~any_jump).sum()) for n in near_t]}
    cell = np.round(xy[tj] / 4.0).astype(int)
    keys, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    tab = []
    for k in range(len(keys)):
        cnt = np.bincount(lab[inv == k], minlength=3)
        if cnt.sum() >= 20:
            tab.append({"entrance_xy": (keys[k] * 4).tolist(), "exit_counts": cnt.tolist()})
    out["entrances"] = sorted(tab, key=lambda d: -sum(d["exit_counts"]))
    out["jumps_in_listed_entrances"] = int(sum(sum(d["exit_counts"]) for d in tab))
    C = np.array([d["exit_counts"] for d in tab], float)
    if len(C) > 1:
        E = C.sum(1, keepdims=True) * C.sum(0, keepdims=True) / C.sum()
        out["entrance_vs_exit_chi2"] = float(((C - E) ** 2 / E).sum())
        out["entrance_vs_exit_dof"] = int((C.shape[0] - 1) * (C.shape[1] - 1))
    return out


def variants(S, wins, rng):
    arows = wins[:, None, None] + FS * np.arange(H)[None, :, None] + np.arange(FS)[None, None]
    A = norm_act(S, arows).astype(np.float32)  # (W, H, FS, 2), true actions
    W = len(wins)
    rep = lambda a: np.repeat(a, M, axis=0)
    masked = A.copy()
    masked[:, -1, 3:] = 0.0
    shuf = rep(A).copy()
    shuf[:, -1, 3:] = A[rng.integers(0, W, size=W * M), -1, 3:]
    zlast = A.copy()
    zlast[:, -1] = 0.0
    out = {"masked": rep(masked), "shuffled_post_jump": shuf, "true": rep(A), "last_block_zero": rep(zlast)}
    return {k: torch.from_numpy(v.reshape(W * M, H, FS * 2)).to(DEV) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------- measuring
def probe_hits(probe, P, n_s):
    dec = torch.cat([probe.predict(P[i:i + 8192]) for i in range(0, len(P), 8192)]).cpu().numpy()
    d_ex = np.linalg.norm(dec[:, None] - pe.EXIT_XY[None], axis=-1)
    return np.where(d_ex.min(-1) <= pe.VALID_R, d_ex.argmin(-1), -1).reshape(-1, n_s)


def summarize(hit):
    if len(hit) == 0:
        return {}
    cover = np.array([len(set(h[h >= 0])) for h in hit])
    v = hit[hit >= 0]
    return {"valid": float((hit >= 0).mean()), "windows_2plus_exits": float((cover >= 2).mean()),
            "exit_share_of_valid": [float((v == e).mean()) if len(v) else None for e in range(3)]}


@torch.no_grad()
def run_variant(model, is_lewm, embW, act, geo, probe, lab_w, noise):
    W = embW.shape[0]
    embM = embW.repeat_interleave(M, 0)
    if is_lewm:
        with torch.autocast(**AMP):
            x = model.step(embM, act, None).to(F64)
        b = x.view(W, M, -1).mean(1)
    else:
        m = model.m
        c, ctx, mask = td.head_ctx(m, embM, act)
        b = td.xpred(m, noise, 0.0, c, ctx, mask).view(W, M, -1).mean(1)
        x = noise.clone()
        for i in range(K):
            s = i / K
            xh = td.xpred(m, x, s, c, ctx, mask)
            x = x + (xh - x) / (1.0 - s) * (1.0 / K)
    w, _ = geo.bary(b)
    hit = probe_hits(probe, x, M)
    nn = geo.nearest(x).view(W, M).cpu().numpy()
    res = {"belief_weights_mean": fl(w.mean(0)), "probe": summarize(hit),
           "latent_share_nearest": [float((nn == e).mean()) for e in range(3)], "by_true_exit": {}}
    for e in range(3):
        sel = lab_w == e
        res["by_true_exit"][EXITS[e]] = {"belief_weights": fl(w[torch.from_numpy(sel).to(DEV)].mean(0)),
                                         "probe": summarize(hit[sel]),
                                         "latent_share_nearest": [float((nn[sel] == j).mean()) for j in range(3)]}
    return res, b


def decompose(b, geo, G, zl):
    """where the predicted mean b (W, D) sits relative to the correct mean m*, the centre of all latents, the (1,7)
    centroid and the last history latent"""
    mstar, g, mu17 = geo.Z.mean(0), G.mean(0), geo.mu[0]
    d = b - mstar
    out = {"dist": {"b_to_mstar": float(d.norm(dim=1).mean()), "b_to_global_mean": float((b - g).norm(dim=1).mean()),
                    "b_to_17_centroid": float((b - mu17).norm(dim=1).mean()), "b_to_last_frame": float((b - zl).norm(dim=1).mean()),
                    "mstar_to_global_mean": float((mstar - g).norm()), "mstar_to_17_centroid": float((mstar - mu17).norm()),
                    "mstar_to_last_frame": float((mstar - zl).norm(dim=1).mean())}}
    for name, v in (("global_mean", (g - mstar)[None].expand_as(d)), ("17_centroid", (mu17 - mstar)[None].expand_as(d)),
                    ("last_frame", zl - mstar)):
        dot = (d * v).sum(1)
        out[f"cos_toward_{name}"] = float((dot / (d.norm(dim=1) * v.norm(dim=1)).clamp_min(1e-12)).mean())
        out[f"frac_toward_{name}"] = float((dot / v.norm(dim=1).pow(2).clamp_min(1e-12)).mean())
    for name, t in (("global_mean", g), ("17_centroid", mu17)):
        X = torch.stack([mstar.expand_as(b), t.expand_as(b), zl], -1)  # (W, D, 3)
        a = torch.linalg.lstsq(X.reshape(-1, 3), b.reshape(-1, 1)).solution[:, 0]
        resid = (b - (X @ a)).norm(dim=1)
        out[f"lstsq_mstar_{name}_last"] = {"coef": fl(a), "resid_over_bias": float((resid / d.norm(dim=1).clamp_min(1e-12)).mean())}
    return out


def one(out_dir, spec):
    t0 = time.time()
    torch.manual_seed(0)
    S = td.setup()
    is_lewm = spec.startswith("lewm:")
    arm = "LeWM" if is_lewm else "DF seq-flow" if "dfseqflow" in spec else "seq-flow"
    res = {"model": spec, "arm": arm, "lambda": float(re.findall(r"lam([0-9.]+)", spec)[-1].rstrip(".")),
           "epoch": td.epoch_of(spec), "M": M, "K": K, "errors": {}, "variants": {}}
    model = pe.LeWMOwn(spec.split(":", 1)[1]) if is_lewm else pe.Ours(spec, S["data"])
    geo_res = {}
    geo, G, Ejw, _, _ = td.geometry(model, S, geo_res)
    res["geometry"] = {k: geo_res["geometry"][k] for k in ("centroid_to_global_mean", "within_exit_rms", "pairs")}
    probe = td.fit_probe(model, S, G)
    lab_w = S["lab_all"][S["widx"]]
    acts = variants(S, S["wins"], np.random.default_rng(11))
    D = Ejw.shape[-1]
    gen = torch.Generator(device=DEV).manual_seed(7)
    noise = torch.randn(len(S["wins"]) * M, D, device=DEV, generator=gen, dtype=torch.float32).to(F64)
    for name in VARIANTS:
        try:
            r, b = run_variant(model, is_lewm, Ejw[:, :H].float(), acts[name], geo, probe, lab_w, noise)
            res["variants"][name] = r
            if name in ("masked", "shuffled_post_jump"):
                res[f"decompose_{name}"] = decompose(b, geo, G, Ejw[:, H - 1])
            p = r["probe"]
            print(f"  {name:19s} belief w {[round(v, 2) for v in r['belief_weights_mean']]} | share of valid "
                  f"{[None if v is None else round(v, 2) for v in p['exit_share_of_valid']]} valid {p['valid']:.2f} "
                  f"2+ {p['windows_2plus_exits']:.2f}", flush=True)
        except Exception:
            res["errors"][name] = traceback.format_exc()
            print(res["errors"][name], flush=True)
    res["sec"] = time.time() - t0
    name = spec.replace("lewm:", "").replace("@", "_ep")
    (out_dir / f"{name}.json").write_text(json.dumps(td.clean(res), indent=1))
    print(f"{spec}: done in {res['sec']:.0f}s, errors: {list(res['errors']) or 'none'}", flush=True)
    return 1 if res["errors"] else 0


# --------------------------------------------------------------------------------------------- tables / figure
def table(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = ROOT.parent
    TAB, FIG = R / "v2/paper_data/teleport", R / "paper/figs/v2/teleport"
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json")) if p.name != "facts.json"]
    order = {"LeWM": 0, "seq-flow": 1, "DF seq-flow": 2}
    recs.sort(key=lambda r: (order[r["arm"]], r["lambda"], r["epoch"]))
    g = td_get
    head = ["arm", "lambda", "epoch", "variant", "belief w(1,7)", "belief w(6,1)", "belief w(6,10)", "valid", "2+ exits",
            "share(1,7)", "share(6,1)", "share(6,10)", "latent nearest (1,7)"]
    rows = []
    for r in recs:
        for v in VARIANTS:
            x = r["variants"].get(v)
            if not x:
                continue
            rows.append([r["arm"], r["lambda"], r["epoch"], v] + [x["belief_weights_mean"][e] for e in range(3)]
                        + [g(x, "probe.valid"), g(x, "probe.windows_2plus_exits")]
                        + [g(x, f"probe.exit_share_of_valid.{e}") for e in range(3)] + [x["latent_share_nearest"][0]])
    fmt = lambda v: "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    with open(TAB / "bias_actions.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    # with the true actions: does the predicted exit follow the window's real exit? (rows: true exit)
    md += ["", "With the window's true actions, share of valid samples on each exit, by the window's true exit:", "",
           "| arm | lambda | epoch | true exit | → (1,7) | → (6,1) | → (6,10) | belief w(1,7) / w(6,1) / w(6,10) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        bt = g(r, "variants.true.by_true_exit") or {}
        for e in EXITS:
            x = bt.get(e, {})
            sh = g(x, "probe.exit_share_of_valid") or [None] * 3
            md.append(f"| {r['arm']} | {r['lambda']:g} | {r['epoch']} | {e} | " + " | ".join(fmt(v) for v in sh)
                      + " | " + " / ".join(fmt(v) for v in (x.get("belief_weights") or [])) + " |")
    md += ["", "Where the masked / shuffled predicted mean sits (fraction of the way from the correct mean m* toward each "
           "target, cosine of the bias with that direction):", "",
           "| arm | lambda | epoch | actions | frac→centre | cos→centre | frac→(1,7) | cos→(1,7) | frac→last frame | cos→last frame | lstsq coef (m*, centre, last) | resid/bias |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        for v in ("masked", "shuffled_post_jump"):
            d = r.get(f"decompose_{v}")
            if not d:
                continue
            ls = d["lstsq_mstar_global_mean_last"]
            md.append(f"| {r['arm']} | {r['lambda']:g} | {r['epoch']} | {v} | {fmt(d['frac_toward_global_mean'])} | "
                      f"{fmt(d['cos_toward_global_mean'])} | {fmt(d['frac_toward_17_centroid'])} | {fmt(d['cos_toward_17_centroid'])} | "
                      f"{fmt(d['frac_toward_last_frame'])} | {fmt(d['cos_toward_last_frame'])} | "
                      f"{', '.join(fmt(c) for c in ls['coef'])} | {fmt(ls['resid_over_bias'])} |")
    fp = out_dir / "facts.json"
    if fp.exists():
        md += ["", "Data facts (fmjepa/teleport_bias.py facts):", "", "```", json.dumps(json.loads(fp.read_text()), indent=1)[:6000], "```"]
    try:  # (added 2026-12-07, the user: "for pusht did the action repeat or not and are we repeating actions here")
        ar = action_repeat_check()
        (out_dir / "action_repeat.json").write_text(json.dumps(td.clean(ar), indent=1))
        md += ["", "Are actions repeated in the data? Consecutive steps of the same episode (identical = every action "
               "dimension within 1e-6; with action repeat 5, ~80% of consecutive pairs would be identical):", "", "```",
               json.dumps(td.clean(ar), indent=1), "```"]
    except Exception:
        md += ["", "action repeat check failed:", "```", traceback.format_exc(), "```"]
    (TAB / "bias_actions.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figure: weight on (1,7) of the predicted mean, and the share of on-exit samples on (1,7), per action setting
    INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.bbox": "tight",
                         "savefig.dpi": 200, "pdf.fonttype": 42})
    shade = {"seq-flow": ("#F5BFA6", "#6E2607"), "DF seq-flow": ("#A8E3CB", "#0B4D35")}

    def col(r):
        if r["arm"] == "LeWM":
            return "#2A78D6"
        ls = sorted({q["lambda"] for q in recs if q["arm"] == r["arm"]})
        t = np.linspace(0.25, 1.0, len(ls)) if len(ls) > 1 else [0.6]
        return mcolors.LinearSegmentedColormap.from_list(r["arm"], list(shade[r["arm"]]))(t[ls.index(r["lambda"])])

    mk = {"masked": dict(marker="o"), "shuffled_post_jump": dict(marker="s", mfc="white"),
          "true": dict(marker="^", mfc="white"), "last_block_zero": dict(marker="x")}
    lab = {"masked": "post-jump actions = 0 (as evaluated)", "shuffled_post_jump": "post-jump actions from other jumps",
           "true": "true actions", "last_block_zero": "last block of actions = 0"}
    off = {v: (i - 1.5) * 0.15 for i, v in enumerate(VARIANTS)}
    truth = None
    for r in recs:
        c = g(r, "variants.masked.by_true_exit")
        if c:
            break
    fig, axs = plt.subplots(2, 1, figsize=(9.6, 4.8), layout="constrained", sharex=True)
    for i, r in enumerate(recs):
        for v in VARIANTS:
            x = r["variants"].get(v)
            if not x:
                continue
            axs[0].plot(i + off[v], x["belief_weights_mean"][0], ls="none", color=col(r), ms=5, **mk[v])
            s17 = g(x, "probe.exit_share_of_valid.0")
            if r["arm"] != "LeWM" and s17 is not None:
                axs[1].plot(i + off[v], s17, ls="none", color=col(r), ms=5, **mk[v])
    for ax in axs:
        ax.axhline(0.32, color=MUTED, lw=0.9, ls="--")
        ax.set_ylim(-0.02, 1.02)
    axs[0].set_title("weight on (1,7) of the predicted mean (flow: prediction from pure noise; LeWM: its prediction)")
    axs[1].set_title("share of on-exit samples on (1,7) (K = 16)")
    axs[1].set_xticks(range(len(recs)))
    axs[1].set_xticklabels([f"{ {'LeWM': 'LeWM', 'seq-flow': 'seq-flow', 'DF seq-flow': 'DF'}[r['arm']]}\nλ {r['lambda']:g}\nep {r['epoch']}"
                             for r in recs], fontsize=7)
    h = [Line2D([], [], color=INK, ls="none", ms=5, label=lab[v], **mk[v]) for v in VARIANTS]
    h.append(Line2D([], [], color=MUTED, ls="--", lw=0.9, label="true share of (1,7)"))
    fig.legend(handles=h, loc="outside right center")
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"bias_actions.{ext}")
    print("wrote", FIG / "bias_actions.png")


def action_repeat_check():
    """Push-T (LeWM's data) and teleport TRAIN: are actions held for several steps (action repeat) or chosen anew
    every step? Reads only the action / episode_idx columns."""
    import os
    import h5py
    import hdf5plugin  # noqa: F401
    out = {}
    base = Path(os.environ["STABLEWM_HOME"]) / "datasets"
    for name in ("pusht_expert_train", "pointmaze_teleport_train"):
        with h5py.File(base / f"{name}.h5", "r") as f:
            a = f["action"][:].astype(np.float64)
            ep = f["episode_idx"][:] if "episode_idx" in f else None
        a = a.reshape(len(a), -1)
        ok = ~np.isnan(a).any(1)
        same = (ep[1:] == ep[:-1]) if ep is not None else np.ones(len(a) - 1, bool)
        pair = same & ok[1:] & ok[:-1]
        d = np.abs(a[1:] - a[:-1]).max(1)[pair]
        mag = np.abs(a[1:][pair]).max(1)
        ident = d < 1e-6
        # longest runs of identical consecutive actions (in steps)
        runs, cur = [], 1
        for x in ident[:200000]:
            if x:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs = np.array(runs + [cur])
        out[name] = {"rows": int(len(a)), "consecutive_pairs": int(pair.sum()),
                     "frac_consecutive_identical": float(ident.mean()),
                     "frac_consecutive_within_1pct": float((d < 0.01 * (mag + 1e-9)).mean()),
                     "median_abs_change": float(np.median(d)), "median_abs_action": float(np.median(mag)),
                     "run_length_hist_first_200k_pairs": {str(k): int((runs == k).sum()) for k in range(1, 8)},
                     "run_length_max": int(runs.max()), "has_episode_idx": ep is not None}
    return out


def td_get(r, path, default=None):
    o = r
    for k in path.split("."):
        if isinstance(o, list):
            try:
                o = o[int(k)]
            except (ValueError, IndexError):
                return default
        elif isinstance(o, dict) and k in o:
            o = o[k]
        else:
            return default
        if o is None:
            return default
    return o


def main():
    out_dir, what = Path(sys.argv[1]), sys.argv[2]
    out_dir.mkdir(parents=True, exist_ok=True)
    if what == "facts":
        S = td.setup()
        f = facts(S)
        (out_dir / "facts.json").write_text(json.dumps(td.clean(f), indent=1))
        print(json.dumps(td.clean(f), indent=1), flush=True)
        return 0
    if what == "table":
        table(out_dir)
        return 0
    return one(out_dir, what)


if __name__ == "__main__":
    sys.exit(main())
