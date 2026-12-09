"""Figures and tables for the teleport collapse analysis (fmjepa/teleport_dynamics.py JSONs; no GPU).

Reads v2/analysis/teleport_dynamics/*.json. Writes
  paper/figs/v2/teleport/dynamics_geometry.{pdf,png}  exit separation over training (encoder side)
  paper/figs/v2/teleport/dynamics_belief.{pdf,png}    the predictor's implied exit weights and the samples, next to an
                                                      exact-denoiser sampler on the same latents (head vs geometry)
  paper/figs/v2/teleport/dynamics_pull.{pdf,png}      the flow loss's pull on landing latents toward the other exits,
                                                      and the loss above the exact denoiser, per noise level
  paper/figs/v2/teleport/dynamics_commit.{pdf,png}    where along sampling the samples choose their exit
  v2/paper_data/teleport/dynamics_summary.{csv,md}, dynamics_ksteps.{csv,md}, dynamics_by_s.csv
Colours: the paper's (LeWM #2A78D6; seq-flow and DF hues light -> dark with lambda, as the other teleport figures).
usage: teleport_dynamics_figs.py [REPO_ROOT]
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
SRC = R / "v2/analysis/teleport_dynamics"
FIG, TAB = R / "paper/figs/v2/teleport", R / "v2/paper_data/teleport"
FLOWS = ("seq-flow", "DF seq-flow")
LEWM_C = "#2A78D6"
SHADE = {"seq-flow": ("#F5BFA6", "#6E2607"), "DF seq-flow": ("#A8E3CB", "#0B4D35")}
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 4, "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})


def g(r, path, default=None):
    """nested lookup 'a.b.0.c' (list indices allowed); default if any part is missing or null"""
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


def load():
    recs = []
    for p in sorted(SRC.glob("*.json")):
        try:
            recs.append(json.loads(p.read_text()))
        except Exception as e:  # a half-written file
            print(f"skip {p.name}: {e}")
    return recs


def lams(recs, arm):
    return sorted({r["lambda"] for r in recs if r["arm"] == arm})


def colour(arm, lam, recs):
    if arm == "LeWM":
        return LEWM_C
    ls = lams(recs, arm)
    cmap = mcolors.LinearSegmentedColormap.from_list(arm, list(SHADE[arm]))
    t = np.linspace(0.25, 1.0, len(ls)) if len(ls) > 1 else [0.6]
    return cmap(t[ls.index(lam)])


def series(recs, arm, lam, path):
    pts = sorted((r["epoch"], g(r, path)) for r in recs if r["arm"] == arm and r["lambda"] == lam)
    pts = [(e, v) for e, v in pts if v is not None]
    return [e for e, _ in pts], [v for _, v in pts]


def groups(recs, with_lewm=True):
    out = [(a, l) for a in FLOWS for l in lams(recs, a)]
    if with_lewm:
        out += [("LeWM", l) for l in lams(recs, "LeWM")]
    return out


def label(arm, lam):
    return f"{arm}, λ {lam:g}"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def true_share(recs):
    for r in recs:
        c = g(r, "facts.true_exit_counts_sampled")
        if c:
            return c[0] / sum(c)
    return None


def fig_geometry(recs):
    panels = (("geometry.pair_dist_over_within_mean", "exit separation\n÷ within-exit spread"),
              ("geometry.pair_dist_over_global_mean", "exit separation\n÷ spread of all latents"),
              ("geometry.pair_dist_over_noise_mean", "exit separation\n÷ flow noise scale √(2D)"),
              ("geometry.eff_rank_global", "effective rank\nof all latents"))
    fig, axs = plt.subplots(1, 4, figsize=(9.2, 2.3), layout="constrained")
    for ax, (path, title) in zip(axs, panels):
        for arm, lam in groups(recs, with_lewm=path != "geometry.pair_dist_over_noise_mean"):
            x, y = series(recs, arm, lam, path)
            if x:
                ax.plot(x, y, marker="o", color=colour(arm, lam, recs), ls="--" if arm == "LeWM" else "-",
                        label=label(arm, lam))
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.set_ylim(bottom=0)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside right center")
    save(fig, "dynamics_geometry")


def fig_belief(recs):
    ts = true_share(recs)
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.4), layout="constrained")
    for arm, lam in groups(recs):
        c = colour(arm, lam, recs)
        x, y = series(recs, arm, lam, "belief.weights_mean.0")
        if x:
            axs[0].plot(x, y, marker="o", color=c, ls="--" if arm == "LeWM" else "-")
        if arm == "LeWM":
            continue
        for ax, path in ((axs[1], "probe.exit_share_of_valid.0"), (axs[2], "probe.windows_2plus_exits")):
            x, y = series(recs, arm, lam, f"sampling.16.{path}")
            if x:
                ax.plot(x, y, marker="o", color=c)
            x, y = series(recs, arm, lam, f"ideal_sampler.16.{path}")
            if x:
                ax.plot(x, y, marker="o", mfc="white", color=c, ls=":")
    if ts is not None:
        for ax in axs[:2]:
            ax.axhline(ts, color=MUTED, lw=0.9, ls="--")
    axs[0].set_title("weight on (1,7) of the predicted mean\n(s = 0; LeWM: its prediction)")
    axs[1].set_title("share of on-exit samples on (1,7)\n(K = 16)")
    axs[2].set_title("windows whose samples reach ≥ 2 exits\n(K = 16)")
    for ax in axs:
        ax.set_xlabel("epoch")
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.set_ylim(-0.02, 1.02)
    h = [Line2D([], [], color=colour(a, l, recs), marker="o", ls="--" if a == "LeWM" else "-", label=label(a, l))
         for a, l in groups(recs)]
    h += [Line2D([], [], color=INK, marker="o", label="model's samples"),
          Line2D([], [], color=INK, marker="o", mfc="white", ls=":", label="exact denoiser on the\nmodel's own latents"),
          Line2D([], [], color=MUTED, ls="--", lw=0.9, label="true share of (1,7)")]
    fig.legend(handles=h, loc="outside right center")
    save(fig, "dynamics_belief")


def pick(recs, arm, lam, ep):
    c = [r for r in recs if r["arm"] == arm and r["lambda"] == lam and r["epoch"] == ep]
    return c[0] if c else None


def fig_pull(recs):
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.6), layout="constrained", sharex=True)
    handles = []
    for row, arm in enumerate(FLOWS):
        for lam in lams(recs, arm):
            c = colour(arm, lam, recs)
            for ep, ls in ((2, "--"), (10, "-")):
                r = pick(recs, arm, lam, ep)
                if r is None or not r.get("loss_by_s"):
                    continue
                s = [d["s"] for d in r["loss_by_s"]]
                axs[row, 0].plot(s, [g(d, "pull.all_toward_others", np.nan) for d in r["loss_by_s"]], color=c, ls=ls)
                axs[row, 1].plot(s, [g(d, "loss_jump", np.nan) - g(d, "loss_ideal_jump", np.nan) for d in r["loss_by_s"]],
                                 color=c, ls=ls)
                if ep == 10:
                    axs[row, 0].plot(s, [g(d, "pull_ideal.all_toward_others", np.nan) for d in r["loss_by_s"]],
                                     color=c, ls=":", lw=1.0)
            handles.append(Line2D([], [], color=c, label=label(arm, lam)))
        axs[row, 0].set_ylabel(f"{arm}\npull toward the other exits")
        axs[row, 1].set_ylabel("loss above the exact denoiser")
        for ax in axs[row]:
            ax.axhline(0, color=MUTED, lw=0.8)
    axs[0, 0].set_title("pull on landing latents toward the\nother exits (> 0 = exits pulled together)")
    axs[0, 1].set_title("flow loss at jumps above the\nexact denoiser (leave-one-out)")
    for ax in axs[1]:
        ax.set_xlabel("noise level s (0 = pure noise, 1 = data)")
    handles += [Line2D([], [], color=INK, ls="--", label="epoch 2"), Line2D([], [], color=INK, label="epoch 10"),
                Line2D([], [], color=INK, ls=":", lw=1.0, label="exact denoiser, epoch 10")]
    fig.legend(handles=handles, loc="outside right center")
    save(fig, "dynamics_pull")


def fig_commit(recs):
    ts = true_share(recs)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4), layout="constrained", sharey=True)
    handles = []
    for ax, arm in zip(axs, FLOWS):
        for lam in lams(recs, arm):
            c = colour(arm, lam, recs)
            for ep, ls in ((2, "--"), (10, "-")):
                r = pick(recs, arm, lam, ep)
                bm = g(r or {}, "sampling.16.belief_model_per_step")
                bi = g(r or {}, "sampling.16.ideal_posterior_at_model_state_per_step")
                if not bm:
                    continue
                s = np.arange(len(bm)) / len(bm)
                ax.plot(s, [b[0] for b in bm], color=c, ls=ls)
                if bi:
                    ax.plot(s, [b[0] for b in bi], color=c, ls=ls, lw=0.9, alpha=0.55)
            handles.append(Line2D([], [], color=c, label=label(arm, lam)))
        if ts is not None:
            ax.axhline(ts, color=MUTED, lw=0.9, ls="--")
        ax.set_title(f"{arm}\nweight on (1,7) along sampling, K = 16")
        ax.set_xlabel("noise level s of the step")
    axs[0].set_ylabel("weight on (1,7)")
    handles += [Line2D([], [], color=INK, ls="--", label="epoch 2"), Line2D([], [], color=INK, label="epoch 10"),
                Line2D([], [], color=INK, lw=0.9, alpha=0.55, label="exact posterior at the\nsame noisy sample"),
                Line2D([], [], color=MUTED, ls="--", lw=0.9, label="true share of (1,7)")]
    fig.legend(handles=handles, loc="outside right center")
    save(fig, "dynamics_commit")


def fmt(v, d=3):
    return "" if v is None else f"{v:.{d}f}" if isinstance(v, float) else str(v)


def tables(recs):
    TAB.mkdir(parents=True, exist_ok=True)
    cols = [("arm", "arm"), ("lambda", "lambda"), ("epoch", "epoch"),
            ("eff_rank", "geometry.eff_rank_global"), ("sep/within", "geometry.pair_dist_over_within_mean"),
            ("sep/global", "geometry.pair_dist_over_global_mean"), ("sep/noise", "geometry.pair_dist_over_noise_mean"),
            ("sep/step", "geometry.pair_dist_over_step_mean"),
            ("land-vs-ord gap (1,7)", "geometry.landing_vs_ordinary_at_exit.0.over_within"),
            ("belief w(1,7)", "belief.weights_mean.0"), ("belief w(6,1)", "belief.weights_mean.1"),
            ("belief w(6,10)", "belief.weights_mean.2"),
            ("K16 valid", "sampling.16.probe.valid"), ("K16 share(1,7)", "sampling.16.probe.exit_share_of_valid.0"),
            ("K16 2+", "sampling.16.probe.windows_2plus_exits"),
            ("ideal K16 share(1,7)", "ideal_sampler.16.probe.exit_share_of_valid.0"),
            ("ideal K16 2+", "ideal_sampler.16.probe.windows_2plus_exits"),
            ("commit s K16", "sampling.16.commit_s_mean"),
            ("jump loss (train s)", "train_weighted.loss_jump"),
            ("pull to others (train s)", "train_weighted.pull.all_toward_others"),
            ("pull to others s=0", "loss_by_s.0.pull.all_toward_others"),
            ("LeWM pull to others", "pull_lewm.all_toward_others")]
    recs = sorted(recs, key=lambda r: (["LeWM", "seq-flow", "DF seq-flow"].index(r["arm"]), r["lambda"], r["epoch"]))
    rows = [[g(r, p) for _, p in cols] + [";".join(r.get("errors", {})) or ""] for r in recs]
    head = [c for c, _ in cols] + ["errors"]
    with open(TAB / "dynamics_summary.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    (TAB / "dynamics_summary.md").write_text("\n".join(md) + "\n")
    # sampling steps K: model vs exact denoiser
    kh = ["arm", "lambda", "epoch"] + [f"{w} K{k} {q}" for k in (4, 16, 64) for w in ("model", "ideal")
                                       for q in ("share(1,7)", "2+")]
    krows = []
    for r in recs:
        if r["arm"] == "LeWM":
            continue
        row = [r["arm"], r["lambda"], r["epoch"]]
        for k in (4, 16, 64):
            for w in ("sampling", "ideal_sampler"):
                row += [g(r, f"{w}.{k}.probe.exit_share_of_valid.0"), g(r, f"{w}.{k}.probe.windows_2plus_exits")]
        krows.append(row)
    with open(TAB / "dynamics_ksteps.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([kh] + krows)
    md = ["| " + " | ".join(kh) + " |", "|" + "---|" * len(kh)] + ["| " + " | ".join(fmt(v) for v in row) + " |"
                                                                   for row in krows]
    (TAB / "dynamics_ksteps.md").write_text("\n".join(md) + "\n")
    # per noise level
    sh = ["arm", "lambda", "epoch", "s", "loss_jump", "loss_ideal_jump", "loss_ordinary", "pull_to_others",
          "pull_to_others_ideal", "pull_to_mean", "pull_norm", "pull_norm_ordinary", "belief_model_w17",
          "belief_ideal_w17"]
    srows = []
    for r in recs:
        for d in r.get("loss_by_s") or []:
            pn = [g(d, f"pull.{e}.norm") for e in "012"]
            pm = [g(d, f"pull.{e}.toward_mean") for e in "012"]
            srows.append([r["arm"], r["lambda"], r["epoch"], d["s"], d["loss_jump"], d["loss_ideal_jump"],
                          d["loss_ordinary"], g(d, "pull.all_toward_others"), g(d, "pull_ideal.all_toward_others"),
                          float(np.mean([v for v in pm if v is not None])) if any(v is not None for v in pm) else None,
                          float(np.mean([v for v in pn if v is not None])) if any(v is not None for v in pn) else None,
                          d.get("pull_norm_ordinary"), g(d, "belief_model.0"), g(d, "belief_ideal.0")])
    with open(TAB / "dynamics_by_s.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([sh] + srows)
    print("wrote", TAB / "dynamics_summary.md", TAB / "dynamics_ksteps.md", TAB / "dynamics_by_s.csv")
    print((TAB / "dynamics_summary.md").read_text())
    print((TAB / "dynamics_ksteps.md").read_text())


def main():
    recs = load()
    print(f"{len(recs)} checkpoints from {SRC}")
    if not recs:
        return
    for fn in (tables, fig_geometry, fig_belief, fig_pull, fig_commit):
        try:
            fn(recs)
        except Exception as e:
            import traceback
            print(f"{fn.__name__} FAILED: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
