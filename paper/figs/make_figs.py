"""Figures for the preprint. Every number below is read from a run artefact (paths in the comments) or a training log.
Palette: validated categorical slots in fixed order (dataviz reference palette): LeWM = slot 1 blue, tuned flow = slot 2
orange, flow + diffusion forcing = slot 3 aqua, shortcut = slot 4 yellow. Marker / line style is a second encoding for print.
usage: python make_figs.py  (writes PDFs next to this file)"""
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FM = HERE.parents[1] / "fmjepa"
DATA = HERE.parent / "data"
# planning protocol: "heldout" (26 Nov fix: held-out start episodes + circular angle check) or "prefix" (old, superseded)
PLAN = os.environ.get("PLAN", "heldout")
PLAN_DIR = FM / ("runs/plan_pusht_heldout" if PLAN == "heldout" else "runs/plan_pusht")
PDATA = DATA / "heldout" if PLAN == "heldout" else DATA

C = {"lewm02": "#2a78d6", "lewm": "#2a78d6", "flow": "#eb6834", "df": "#1baf7a", "sc": "#eda100"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e6e5e1"
MV, MC, VIO = INK2, MUTED, "#6250d6"  # metric colours (valid / cover) and loss-form colour, never model colours
MK = {"lewm02": "o", "lewm": "o", "flow": "s", "df": "D", "sc": "^"}
NAME = {"lewm02": "LeWM", "lewm": "LeWM", "flow": "Seq-flow", "df": "Seq-flow + DF", "sc": "Seq-flow + DF + shortcut"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
W1, W2 = 3.4, 7.0  # IEEE column / page width (in)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)




# ---------------------------------------------------------------- F: all collapse modes with real data (Fig. 4)
def fig_collapse_modes():
    import teaser_plot as tp
    fig = plt.figure(figsize=(W2, 4.35))
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.22], hspace=.02)
    ax = top.subplots(1, 4, gridspec_kw=dict(width_ratios=[1.15, 1.15, 1, 1]))
    top.subplots_adjust(wspace=.55, bottom=.36, top=.86, left=.06, right=.99)
    # (a, b) R1 on seq-flow: velocity loss (S_R1_vel, 2k steps; note: this branch samples s uniformly) vs the paper's
    # x-prediction seq-flow (LC_flow_lam025_20k, first 2k steps); same lambda 0.025
    runs = {"velocity loss": ("S_R1_vel", VIO, "s"), "x-prediction loss": ("LC_flow_lam025_20k", INK2, "D")}
    for lab, (r, col, mk) in runs.items():
        rec = [d for d in (json.loads(l) for l in open(FM / "runs" / r / "log.jsonl")) if d["it"] <= 2000]
        it = [d["it"] for d in rec]
        ax[0].plot(it, [d["z_std"] for d in rec], "-" + mk, color=col, label=lab, ms=2.5, markevery=2)
        ax[1].plot(it, [d["sigreg"] for d in rec], "-" + mk, color=col, ms=2.5, markevery=2)
    ax[0].set(xlabel="training step", ylabel="latent std per dim", title="(a) R1: latent spread", ylim=(-0.03, 1.05))
    ax[1].set(xlabel="training step", ylabel="SIGReg statistic", title="(b) R1: SIGReg saturates", ylim=(0, 60))
    ax[0].legend(loc="upper center", bbox_to_anchor=(1.25, -.3), ncol=2)
    # (c, d) R2 on seq-flow: too much SIGReg (S_R3_lam05 / S_R3_lam2, 2k steps) vs healthy seq-flow (LS_flow_lam025, 4k)
    rr = {"reference\n$\\lambda$=.025": "LS_flow_lam025", "R2\n$\\lambda$=0.5": "S_R3_lam05", "R2\n$\\lambda$=2": "S_R3_lam2"}
    res = {k: json.load(open(FM / "runs" / v / "result.json")) for k, v in rr.items()}
    x = np.arange(3)
    for j, (key, lab) in enumerate((("agent", "agent"), ("block", "block"))):
        v = [max(res[k]["probe"][key], 0) for k in rr]
        ax[2].bar(x + (j - .5) * .36, v, .34, color=[INK2, MUTED][j], label=lab)
    ax[2].set_xticks(x, list(rr), fontsize=6)
    ax[2].set(ylabel="state probe $R^2$", title="(c) R2 (Push-T): state probe", ylim=(0, 1.05))
    ax[2].legend(loc="upper center", bbox_to_anchor=(.5, -.42), ncol=2, fontsize=5.8)
    ax[2].grid(axis="x", visible=False)
    c1 = [res[k]["rollout"]["h1"]["copy_ratio"] for k in rr]
    sa = [res[k]["rollout"]["h1"]["shufA_ratio"] for k in rr]
    ax[3].bar(x - .18, c1, .34, color=MUTED, label="1-step copy ratio")
    ax[3].bar(x + .18, sa, .34, color=VIO, label="action-shuffle ratio")
    ax[3].axhline(1, color=INK2, lw=.6, ls=":")
    for i in range(3):
        ax[3].text(x[i] - .18, c1[i] + .03, f"{c1[i]:.2f}", ha="center", fontsize=5.4, color=INK2)
        ax[3].text(x[i] + .18, sa[i] + .03, f"{sa[i]:.2f}", ha="center", fontsize=5.4, color=INK2)
    ax[3].set_xticks(x, list(rr), fontsize=6)
    ax[3].set(title="(d) R2 (Push-T): prediction", ylim=(0, max(max(c1), max(sa)) * 1.2))
    ax[3].legend(loc="upper center", bbox_to_anchor=(.5, -.42), ncol=1, fontsize=5.8)
    ax[3].grid(axis="x", visible=False)
    # (e-g) teleport: where K=8 samples land at teleport cells (diag_teleport DUMP, 251 windows x 16 samples)
    # the reference model (lambda = 0.037) is Fig. 1b; only the R3 model is shown here
    bx = [bot.subplots(1, 1)]
    bot.subplots_adjust(left=.27, right=.73, top=.9, bottom=.05)
    dumps = (("tele_samples_T58_lam015_K8", "(e) teleport, R3, $\\lambda$=0.015 ($K$=8)"),)
    for a, (f, tt) in zip(bx, dumps):
        if not (FM / "runs" / f"{f}.npz").exists():  # dump not produced yet
            tp.maze(a, f"{tt}: (samples pending)")
            continue
        d = np.load(FM / "runs" / f"{f}.npz")
        P = d["xy"].reshape(-1, 2)
        cat = tp.classify(P, np.repeat(d["xy_pre"][None], d["xy"].shape[0], 0).reshape(-1, 2))
        tp.maze(a, f"{tt}: valid {np.mean(cat == 'valid'):.2f}")
        for k, c in tp.COL.items():
            m = cat == k
            if m.any():
                a.scatter(*P[m].T, s=1.0, c=c, alpha=.35, lw=0, label=k)
    from matplotlib.lines import Line2D
    bot.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=3, label=k) for k, c in tp.COL.items()],
               loc="center left", ncol=1, fontsize=6, frameon=False, bbox_to_anchor=(.75, .5))
    save(fig, "collapse_modes")


# ---------------------------------------------------------------- F: lambda phase picture (R2 <-> R3), COLLAPSE.md table + LSWEEP
def fig_lambda_phase():
    # teleport, seq-flow, plain lambda, 10k steps (diag_teleport: T58_lam015 K=8; TR_flow_lam02/05/09 and T58_lam037 K=16)
    lam = [0.015, 0.02, 0.037, 0.05, 0.09]
    valid, cover = [0.10, 0.14, 0.71, 0.70, 0.79], [0.59, 0.96, 2.27, 2.27, 2.44]
    lw_lam, lw_valid = [0.02, 0.037, 0.09], [0.0, 0.0, 0.0]  # LeWM (TR_lewm_lam02/037, T0): never valid
    fig, ax = plt.subplots(1, 2, figsize=(W2, 1.95))
    ax[0].plot(lam, valid, "-" + MK["flow"], color=C["flow"])
    ax[0].plot(lw_lam, lw_valid, "-" + MK["lewm"], color=C["lewm"])
    ax[0].plot([0.037], [0.65], MK["df"], color=C["df"], ls="none")
    ax[0].set_xscale("log")
    ax[0].set_xticks(lam, ["0.015", "0.02", "0.037", "0.05", "0.09"])
    ax[0].minorticks_off()
    ax[0].axvspan(0.013, 0.024, color=GRID, alpha=.6, lw=0)
    ax[0].text(0.0135, 0.80, "R3: poor landing\nprecision", fontsize=6.5, color=INK2)
    ax[0].annotate("$K$=8", (0.015, 0.10), (2, 6), textcoords="offset points", fontsize=5.6, color=INK2)
    ax[0].set(xlabel=r"SIGReg weight $\lambda$ (log)", ylabel="valid fraction", ylim=(-0.03, 0.95), title="(a) teleport: valid samples vs $\\lambda$ ($K$=16)")
    # Push-T next-latent prediction error vs lam: one-step MSE relative to copying the last latent (each model's own
    # latent space; 1 = no better than copying). FINAL lines of fmjepa/logs/LS_*.log (4k steps), S_R3_lam05/2 (seq-flow,
    # 2k steps, R2) and the 20k models of Fig. results (L0d_det_det_20k, LC_flow_lam025_20k, DF_min9_lam025_20k).
    cr1 = {"lewm": ([0.01, 0.02, 0.045, 0.09, 0.18], [0.43, 0.45, 0.51, 0.64, 0.79]),
           "flow": ([0.0075, 0.015, 0.025, 0.037], [1.59, 0.72, 0.82, 0.97])}
    for arm in ("lewm", "flow"):
        ax[1].plot(*cr1[arm], "-" + MK[arm], color=C[arm])
    ax[1].plot([0.5, 2.0], [1.28, 1.22], MK["flow"], color=C["flow"], mfc="none", ls="none")
    # one star per training seed (seed 0, seed 1): h1 copy ratio at 20k from the FINAL log lines
    for arm, lam_, v, dx in (("lewm02", 0.02, 0.50, 1.0), ("lewm02", 0.02, 0.41, 1.0), ("flow", 0.025, 0.52, 0.96),
                             ("flow", 0.025, 0.51, 0.96), ("df", 0.025, 0.49, 1.04), ("df", 0.025, 0.53, 1.04)):
        ax[1].scatter([lam_ * dx], [v], marker="*", s=55, facecolor="none", edgecolor=C[arm], lw=0.9, zorder=5)
    ax[1].axhline(1.0, color=MUTED, lw=0.6, ls=":")
    ax[1].text(0.12, 0.93, "copy last latent", fontsize=6, color=INK2)
    ax[1].set_xscale("log")
    ax[1].set(xlabel=r"SIGReg weight $\lambda$ (log)", ylabel="next-latent error\n(relative to copy)", ylim=(0.3, 1.7),
              title="(b) Push-T: next-latent error vs $\\lambda$")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=C[a], marker=MK[a], ls="-" if a != "df" else "none", label=NAME[a]) for a in ("lewm", "flow", "df")]
    hs += [Line2D([], [], color=INK2, ls="-", label="$\\lambda$ sweep (teleport 10k, Push-T 4k steps)"),
           Line2D([], [], color=INK2, marker="s", mfc="none", ls="none", label="2k-step run (R2)"),
           Line2D([], [], color=INK2, marker="*", mfc="none", ms=8, ls="none", label="20k-step model")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    save(fig, "lambda_phase")




# ---------------------------------------------------------------- F: multi-step rollout error (logs/diag_rollout_K.log)
def fig_rollout():
    h = np.arange(1, 6)
    # Push-T (logs/diag_rollout_K.log) and teleport (logs/diag_rollout_tele.log, DF: diag_rollout_tele_df.log), validation windows, copy ratio
    pusht = {("lewm02", "deterministic"): [.50, .48, .49, .51, .53],  # lambda-matched LeWM (logs/diag_rollout_lamlewm.log)
             ("flow", "K=1 (one step)"): [.45, .45, .50, .54, .57], ("flow", "K=4 sample"): [.54, .54, .59, .63, .68],
             ("df", "K=1 (one step)"): [.41, .42, .43, .46, .49], ("df", "K=4 sample"): [.48, .49, .51, .55, .61]}
    tele = {("lewm02", "deterministic"): [.02, .01, .01, .01, .01],  # TR_lewm_lam037 (logs/diag_rollout_tele_lewm037.log)
            ("flow", "K=1 (one step)"): [.05, .06, .06, .06, .07], ("flow", "K=4 sample"): [.03, .03, .03, .03, .04],
            # seq-flow + DF on teleport (TDF_min9_lam037, logs/diag_rollout_tele_df.log)
            ("df", "K=1 (one step)"): [.07, .09, .11, .12, .13], ("df", "K=4 sample"): [.05, .04, .03, .03, .04]}
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5))
    fig.subplots_adjust(wspace=.25, left=.07, right=.99, top=.92, bottom=.36)
    for a_, series, title in ((ax[0], pusht, "(a) Push-T"), (ax[1], tele, "(b) teleport")):
        for (arm, mode), y in series.items():
            smp = "sample" in mode and "mean of" not in mode
            avg = "mean of" in mode
            a_.plot(h, y, (":" if avg else "--" if smp else "-") + MK[arm], color=C[arm], ms=4, mfc="white" if (smp or avg) else C[arm],
                    mew=1.1, label=f"{NAME[arm]}, {mode}")
        a_.set(xlabel="rollout step h", xticks=h, title=title)
    hd, lb = [], []
    for a_ in ax:
        for hh, ll in zip(*a_.get_legend_handles_labels()):
            if ll not in lb:
                hd.append(hh); lb.append(ll)
    fig.legend(hd, lb, loc="lower center", bbox_to_anchor=(.5, 0), fontsize=6, ncol=3, columnspacing=1.2, handlelength=3.2, frameon=False)
    ax[0].set(ylabel="error / copy-last baseline", ylim=(.35, .85))
    ax[1].set(ylim=(0, .145))
    save(fig, "rollout")














def fig_results():
    fig, ax = plt.subplots(1, 3, figsize=(W2 * .9, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    fig.subplots_adjust(wspace=.62, left=.08, right=.99, top=.88, bottom=.24)
    ax = [None] + list(ax)  # keep the panel indices below; panel (a) (branching vs K) moved to fig_k_effect
    # (b, c) teleport representation and prediction (diag_teleport, 251 teleport windows)
    # teleport, 251 teleport windows, K=16 (fmjepa/logs/teleclean_unmasked.log: matched K=16 fixed-code run for all three models)
    for a_, vals, yl, tt in ((ax[1], (2.64, .50, .75), "error on true landing\n(maze units)", "(a) probe error"),
                             (ax[2], (.653, .466, .500), "copy-normalised ES\n(own latent space)", "(b) teleport ES")):
        for i, (arm, v) in enumerate(zip(("lewm", "flow", "df"), vals)):
            a_.bar(i, v, .62, color=C[arm])
            a_.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=INK2)
        a_.set_xticks([0, 1, 2], ["LeWM", "Seq-\nflow", "Seq-flow\n+ DF"])
        a_.set(ylabel=yl, title=tt, ylim=(0, max(vals) * 1.25))
        a_.grid(axis="x", visible=False)
    # (d) Push-T planning success per seed, corrected held-out protocol (runs/plan_pusht_heldout/*_h3_4[2-5].json)
    arms = {"lewm02": "LC_lewm_lam020_20k", "flow": "LC_flow_lam025_20k", "df": "DF_min9_lam025_20k"}
    for i, (arm, run) in enumerate(arms.items()):
        allv = []
        for tr, dx, fill in (("", -.15, True), ("_s1", .15, False)):  # two training seeds: filled = seed 0, hollow = seed 1
            v = [json.load(open(f))["success_rate"] for f in sorted(glob.glob(str(FM / "runs/plan_pusht_heldout" / f"{run}{tr}_h3_4[2-5].json")))]
            if len(v) < 4:
                continue
            allv += v
            x = np.full(len(v), i + dx) + np.linspace(-.07, .07, len(v))
            ax[3].scatter(x, np.array(v) * 100, s=10, marker=MK[arm], zorder=3, lw=.7,
                          facecolor=C[arm] if fill else "none", edgecolor=C[arm])
        ax[3].bar(i, np.mean(allv) * 100, .6, color=C[arm], alpha=.35)
        ax[3].text(i, 29.3, f"{int(round(np.mean(allv) * len(allv) * 50))}/{len(allv) * 50}", ha="center", fontsize=6.2, color=INK2)
    ax[3].set_xticks(range(len(arms)), ["LeWM", "Seq-\nflow", "Seq-flow\n+ DF"])
    # bars = mean over planning runs, dots = single planning runs (explained in the caption; no legend)
    ax[3].set(ylabel="planning success (%)", ylim=(0, 31), title="(c) Push-T planning")
    ax[3].grid(axis="x", visible=False)
    save(fig, "results")


def fig_exploit_slope():
    # dataset-action success: model-free replay in a fresh simulator per trial (fmjepa/replay_data.py 42-45 -> 96.5%);
    # the in-diagnostic replay shares the simulator with the model's own rollout and varies slightly between models
    """Fig. 9 alternative: slope chart. For every held-out episode a line joins the model's PREDICTED squared latent
    distance to the goal at the end of the plan (left) with the ACTUAL distance of the frame the simulator reached when
    that plan was executed open-loop (right). Coloured: CEM's plan; grey: the dataset's own actions. Bold: medians."""
    files = {"lewm02": "LC_lewm_lam020_20k", "flow": "LC_flow_lam025_20k", "df": "DF_min9_lam025_20k"}
    # pooled over planning seeds 42-45 (data/heldout/pexploit_seeds, fixed simulator reset); fall back to seed 42 only
    have, per_seed = {}, {}
    for a, r in files.items():
        fs = sorted(glob.glob(str(DATA / "heldout" / "pexploit_seeds" / f"s4[2-5]_{r}_K1.npz")) +
                    glob.glob(str(DATA / "heldout" / "pexploit_seeds" / f"s4[2-5]_{r}_s1_K1.npz")))  # both training seeds
        if not fs and (DATA / "heldout" / f"pexploit_{r}_K1.npz").exists():
            fs = [str(DATA / "heldout" / f"pexploit_{r}_K1.npz")]
        if fs:
            ds = [np.load(f) for f in fs]
            have[a] = {k: np.concatenate([d[k] for d in ds]) for k in ds[0].files}
            per_seed[a] = [(d["marg_cem"] < 1).mean() * 100 for d in ds]
    fig, ax = plt.subplots(1, len(have), figsize=(W2, 2.4), sharey=True)
    fig.subplots_adjust(wspace=.12, left=.08, right=.99, top=.85, bottom=.36)
    x = np.array([0, 1])
    for a_, (arm, d) in zip(ax, have.items()):
        for pk, ak, col, lab in (("pred_exp", "act_exp", MUTED, "dataset actions (median)"), ("pred_cem", "act_cem", C[arm], "CEM plan, model colour (median)")):
            P, A = np.maximum(d[pk], .3), np.maximum(d[ak], .3)
            for p_, q_ in zip(P, A):
                a_.plot(x, [p_, q_], "-", color=col, alpha=.18, lw=.6)
            a_.plot(x, [np.median(P), np.median(A)], "-o", color=col if col != MUTED else INK2, lw=2.2, ms=4, label=lab, zorder=5)
            a_.text(1.06, np.median(A), (f"{np.median(A):.1f}" if np.median(A) < 10 else f"{np.median(A):.0f}"), va="center", fontsize=6, color=INK2)
            a_.text(-.06, np.median(P), (f"{np.median(P):.1f}" if np.median(P) < 10 else f"{np.median(P):.0f}"), va="center", ha="right", fontsize=6, color=INK2)
        # dataset actions are the same for every model: 49/50 = 98% with a clean simulator reset (same 50 episodes)
        a_.set_title(f"{NAME[arm]}  (n={len(d['pred_cem'])})\nopen-loop success: CEM {np.mean(per_seed[arm]):.2f}%, data 96.5%", fontsize=6.6)
        a_.set_yscale("log")
        a_.set_xticks(x, ["predicted\nby the model", "actual\n(simulator)"], color=INK2)
        a_.set_xlim(-.35, 1.35)
        a_.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color=C[a], marker="o", lw=2.2, ms=4, label=f"CEM plan, {NAME[a]} (median)") for a in have]
    hd += [Line2D([], [], color=INK2, marker="o", lw=2.2, ms=4, label="dataset actions (median)"),
           Line2D([], [], color=MUTED, lw=0.8, alpha=.6, label="one trial (thin lines)")]
    fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=6.2, frameon=False, bbox_to_anchor=(.5, -0.01))
    ax[0].set_ylabel("squared latent distance\nto the goal at plan end")
    save(fig, "exploit_slope")




# ---------------------------------------------------------------- F: impact of the number of Euler steps K, deterministic vs stochastic
def fig_k_effect():
    # rollout copy ratios at h=5 (logs/diag_rollout_K.log Push-T; logs/diag_rollout_tele*.log teleport), single sample per window
    Ks = [1, 4, 16]
    pusht = {"flow": [.57, .68, .77], "df": [.49, .61, .71]}
    tele = {"flow": [.07, .04, .04], "df": [.13, .04, .04]}
    lewm_pt, lewm_te = .53, .01  # Push-T: LeWM lam .02 (diag_rollout_lamlewm); teleport updated with TR_lewm_lam037
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1.1, .8]))
    fig.subplots_adjust(wspace=.5, left=.06, right=.99, top=.86, bottom=.3)
    for a_, series, ref, title in ((ax[0], pusht, lewm_pt, "(a) Push-T: rollout error"), (ax[1], tele, lewm_te, "(b) teleport: rollout error")):
        for arm, y in series.items():
            a_.plot(Ks, y, "-" + MK[arm], color=C[arm], ms=4, label=NAME[arm])
        a_.axhline(ref, color=C["lewm"], ls="--", lw=1, label="LeWM (deterministic)")
        a_.set_xscale("log", base=2)
        a_.set_xticks(Ks, [str(k) for k in Ks])
        a_.minorticks_off()
        a_.set(xlabel="Euler steps K", title=title)
    ax[0].set(ylabel="5-step error / copy-last", ylim=(.4, .82))
    ax[1].set(ylim=(0, .145))
    # (c) teleport branching vs K (diag_teleport T58_lam037, 16 samples per window)
    K = [1, 2, 4, 8, 16]
    ax[2].plot(K, [.02, .35, .63, .71, .71], "-" + MK["flow"], color=C["flow"], ms=4)
    ax[2].plot(K, [.00, .25, .60, .70, .65], "-" + MK["df"], color=C["df"], ms=4)  # TDF_min9_lam037 (chain_KDF + K=16)
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks(K, [str(k) for k in K])
    ax[2].minorticks_off()
    ax[2].set(xlabel="Euler steps K", ylabel="valid fraction", ylim=(0, .9), title="(c) teleport: valid samples")
    # (d) Push-T planning success, seq-flow + DF, K=1 vs K=4 (held-out, 4 planning seeds)
    for i, (lab, v) in enumerate((("K=1", [14, 12, 6, 10]), ("K=4", [4, 4, 14, 8]))):
        ax[3].bar(i, np.mean(v), .6, color=C["df"], alpha=.45 if i else .8)
        ax[3].scatter(np.full(4, i) + np.linspace(-.15, .15, 4), v, s=6, color=INK2, lw=0, zorder=3)
        ax[3].text(i, np.mean(v) + 4.5, f"{np.mean(v):.1f}%", ha="center", fontsize=6.2, color=INK2)
    ax[3].set_xticks([0, 1], ["K=1", "K=4"])
    ax[3].set(ylabel="planning success (%)", ylim=(0, 21), title="(d) Push-T planning")
    ax[3].grid(axis="x", visible=False)
    hd, lb = ax[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="lower center", ncol=3, fontsize=6.2, frameon=False, bbox_to_anchor=(.38, 0))
    save(fig, "k_effect")


# ---------------------------------------------------------------- F: long-horizon open-loop rollout vs the simulator (fmjepa/diag_longroll.py)
def fig_longroll(src=None):
    from matplotlib.lines import Line2D

    src = Path(src or os.environ.get("LONGROLL_DIR") or DATA / "longroll_rbf")  # RBF probe (user: full position content)
    arms = {"lewm02": "LC_lewm_lam020_20k", "flow": "LC_flow_lam025_20k", "df": "DF_min9_lam025_20k"}
    curves = ("lat_err", "block_err", "agent_err")
    references = ("block_copy", "agent_copy", "block_floor", "agent_floor")
    models = {}
    for arm, run in arms.items():
        with np.load(src / f"longroll_{run}.npz") as d:
            order = np.argsort(d["window_start"])
            starts = d["window_start"][order]
            episodes = d["episode_id"][order]
            if len(starts) == 0 or np.any(np.diff(starts) == 0):
                raise ValueError(f"{run} must have unique held-out window starts")
            cap = int(d["nval_cap"]) if "nval_cap" in d else -1
            if not models:
                common_starts, common_episodes, h = starts, episodes, d["h"]
                common_cap = cap
            elif not (np.array_equal(starts, common_starts) and np.array_equal(episodes, common_episodes)
                      and np.array_equal(d["h"], h) and cap == common_cap):
                raise ValueError(f"{run} does not use the same window starts, episodes, horizons, and cap")

            n_draws = int(d["n_draws"])
            metrics = {}
            for key in curves:
                values = d[key]
                if values.shape != (n_draws, len(starts), len(h)):
                    raise ValueError(f"{run} has an invalid shape for {key}")
                metrics[key] = values.mean(axis=0, dtype=np.float64)[order]
            for key in references:
                metrics[key] = d[key][order]
            displacement = d["block_displacement_true"][order]
            predicted = d["block_displacement_pred"]
            if predicted.shape != (n_draws, len(starts)) or displacement.shape != starts.shape:
                raise ValueError(f"{run} has an invalid endpoint displacement shape")
            if not models:
                true_displacement = displacement
            elif not np.allclose(displacement, true_displacement):
                raise ValueError(f"{run} does not use the same true block displacement")
            metrics["endpoint"] = (predicted[:, order] - displacement).mean(axis=0, dtype=np.float64)
            models[arm] = (n_draws, metrics)

    _, groups, count = np.unique(common_episodes, return_inverse=True, return_counts=True)
    n_episodes = len(count)
    # The same bootstrap episode multiplicities apply to all models, metrics and horizons.
    weights = np.random.default_rng(0).multinomial(n_episodes, np.full(n_episodes, 1 / n_episodes), size=10_000)
    weights = weights / n_episodes

    def episode_means(values):
        values = values.reshape(len(common_starts), -1)
        totals = np.zeros((n_episodes, values.shape[1]))
        np.add.at(totals, groups, values)
        return totals / count[:, None]

    def estimate(values):
        means = episode_means(values)
        lo, hi = np.percentile(weights @ means, [2.5, 97.5], axis=0)
        return means.mean(axis=0), lo, hi

    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.95), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    fig.subplots_adjust(wspace=.47, left=.075, right=.985, top=.85, bottom=.36)
    PCT = 100 / 512  # simulator units -> % of the arena width (512 units)
    floors = {}
    for row, (arm, (_, metrics)) in enumerate(models.items()):
        for panel, key in zip(ax, curves):
            mean, lo, hi = estimate(metrics[key])
            if panel is not ax[0]:
                mean, lo, hi = mean * PCT, lo * PCT, hi * PCT
            panel.fill_between(h, lo, hi, color=C[arm], alpha=.16, lw=0)
            me = max(1, len(h) // 6)
            panel.plot(h, mean, "-" + MK[arm], color=C[arm], ms=2.5, markevery=(row % me, me),  # staggered markers
                       label=NAME[arm], lw=1.2, zorder=4 if arm.startswith("lewm") else 3)  # overlapping curves stay visible
        for key in ("block_floor", "agent_floor"):
            floors.setdefault(key, []).append(episode_means(metrics[key]).mean(axis=0))
        mean, lo, hi = (v * PCT for v in estimate(metrics["endpoint"]))
        ax[3].hlines(row, lo.item(), hi.item(), color=C[arm], lw=1.15)
        ax[3].plot(mean.item(), row, MK[arm], color=C[arm], ms=4)
        ax[3].text(mean.item(), row - .22, f"{mean.item():.0f}", ha="center", va="bottom", fontsize=6, color=INK2)

    baseline = next(iter(models.values()))[1]
    for panel, key in ((ax[1], "block_copy"), (ax[2], "agent_copy")):
        panel.plot(h, episode_means(baseline[key]).mean(axis=0) * PCT, ":", color=INK2, lw=1.1)
    for panel in ax[:3]:
        panel.set(xlabel="Rollout step", xticks=[step for step in (1, 5, 10, 18) if step in h])
    ax[0].set(ylabel="Error / latent variance", title="(a) Latent drift")
    ax[1].set(ylabel="Error (% of arena)", title="(b) Block position")
    ax[2].set(ylabel="Error (% of arena)", title="(c) Agent position")
    ax[3].axvline(0, color=MUTED, lw=.85, zorder=2)
    ax[3].set(xlabel="Pred. − true (% of arena)", title=f"(d) Block motion at $h={h[-1]}$",
              ylim=(len(models) - .45, -.65))
    ax[3].set_yticks(range(len(models)), [{"lewm": "LeWM", "lewm02": "LeWM", "flow": "Seq-flow", "df": "Seq-flow\n+ DF"}.get(a, NAME[a]) for a in models],
                     fontsize=6.5)
    ax[3].tick_params(axis="y", length=0)
    ax[3].text(-.6, -.52, "0 = correct", ha="right", va="center", fontsize=5.6, color=INK2)
    ax[3].text(-.6, len(models) - .62, "< 0: too little motion", ha="right", va="center", fontsize=5.6, color=INK2)
    ax[3].grid(axis="y", visible=False)

    handles, _ = ax[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK2, ls=":", label="Copy last state")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(.5, .025))
    save(fig, "longroll")
    draws = ", ".join(f"{NAME[arm]} {n_draws}" for arm, (n_draws, _) in models.items())
    coverage = "all eligible windows" if common_cap < 0 else f"window cap {common_cap:,}"
    caption = (f"{len(common_starts):,} windows from {n_episodes} held-out episodes ({coverage}). "
               f"Draw counts per window are {draws}. "
               "Curves and dots average draws within windows and windows within episodes, then weight episodes equally. "
               "Ribbons and intervals use pointwise 2.5th and 97.5th percentiles from 10,000 shared episode bootstrap "
               "resamples. The endpoint panel pairs predicted and true net displacement within the same window.")
    print(caption)
    return caption


# ---------------------------------------------------------------- F: compute budget (local)




# ---------------------------------------------------------------- compounding error: autoregressive vs teacher-forced
def fig_compound():
    import re
    srcs = (("lewm02", FM / "logs" / "compound_bnfix.log", "LC_lewm_lam020_20k"),
            ("flow", FM / "logs" / "heldout_compound_fix.log", "LC_flow_lam025_20k"),
            ("df", FM / "logs" / "heldout_compound_fix.log", "DF_min9_lam025_20k"))
    h = np.arange(1, 6)
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    fig.subplots_adjust(wspace=.08, left=.07, right=.99, top=.86, bottom=.33)
    for a_, (arm, f, run) in zip(ax, srcs):
        for line in open(f):
            if not line.startswith(run + " ") or "AR err" not in line:
                continue
            src = "CEM plan" if "CEM plan" in line else "dataset actions"
            ar = [float(v) for v in re.search(r"AR err h1\.\.5\s+([\d.\s]+)\|", line).group(1).split()]
            tf = [float(v) for v in re.search(r"TF err\s+([\d.\s]+)\|", line).group(1).split()]
            tv = float(np.load(DATA / "longroll_v2" / f"longroll_{run}.npz")["latent_var"])  # same encoder, val frames
            ar, tf = [v / tv for v in ar], [v / tv for v in tf]  # error / total latent variance (scale-free, as Fig. longroll a)
            col = C[arm] if src == "CEM plan" else INK2
            a_.plot(h, ar, "-o", color=col, ms=3.5, lw=1.6, label=f"{src}: autoregressive")
            a_.plot(h, tf, "--o", color=col, ms=3.5, lw=1.1, mfc="white", label=f"{src}: teacher-forced")
        a_.set(title=NAME[arm], xlabel="rollout step h", xticks=h)
    ax[0].set_ylabel("error / latent variance")
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color=INK2, ls="-", marker="o", ms=3.5, label="autoregressive (model feeds back its own predictions)"),
          Line2D([], [], color=INK2, ls="--", marker="o", ms=3.5, mfc="white", label="teacher-forced (history = true encoded frames)"),
          Line2D([], [], color=INK2, lw=2, label="dataset actions (grey)"),
          Line2D([], [], color=C["lewm02"], lw=2, label="CEM's plan, LeWM"),
          Line2D([], [], color=C["flow"], lw=2, label="CEM's plan, seq-flow"),
          Line2D([], [], color=C["df"], lw=2, label="CEM's plan, seq-flow + DF")]
    fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=6.3, frameon=False, bbox_to_anchor=(.5, 0))
    save(fig, "compound")


if __name__ == "__main__":  # the figures of paper/main.tex (Fig. 1 comes from teaser_plot.py)
    for f in (fig_collapse_modes, fig_compound, fig_exploit_slope, fig_k_effect, fig_lambda_phase, fig_longroll, fig_results, fig_rollout):
        f()
