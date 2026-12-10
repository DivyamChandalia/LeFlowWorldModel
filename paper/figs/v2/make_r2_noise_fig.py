"""Figures and tables: the R2 mechanism, SIGReg-gradient noise, on Push-T (seq-flow, the 10-epoch finals' schedule).
1. Causal test over the first 35,000 steps (experiments/v2/r2_noise.sh): lambda 2 with 1,024 SIGReg projections
   (L_seqflow_lam2, job lodestar), lambda 2 with 8,192 projections (same expected objective, less gradient noise) and
   lambda 1.25 with 1,024 (the noise-equivalent weight); lambda 0.11 (P_seqflow_lam0.11, before 35k its rerun
   E_seqflow_lam0.11) for reference.
2. Full training (experiments/v2/noise_full.sh): lambda 0.11 and 2, each with 1,024 projections (the finals
   P_seqflow_lam0.11, L_seqflow_lam2) and with 8,192 (F_seqflow_lam{0.11,2}_proj8192).
Panels: (a) measured noise of lambda x the SIGReg encoder gradient (the manipulation check), (b) block angle probe R^2,
(c) agent position probe R^2, (d) shuffled / true-action error, one step ahead.
Data: v2/runs/<run>/{args.json,eval.jsonl,result.json,theory.jsonl}; for the finals without in-training theory rows,
the checkpoint measurements v2/runs/lambda_theory/ckpt/<run>[_step<N>].json.
Outputs: paper/figs/v2/r2_noise.{pdf,png} + v2/paper_data/pusht_r2_noise.{csv,md} (the paper's Fig. 4: 2 and the
lambda 1.25 arm of 1), paper/figs/v2/r2_noise_causal.{pdf,png} + v2/paper_data/pusht_r2_noise_causal.{csv,md} (1),
paper/figs/v2/r2_noise_full.{pdf,png} + v2/paper_data/pusht_r2_noise_full.{csv,md} (2).
usage, from the repository root: python paper/figs/v2/make_r2_noise_fig.py"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42})
# (run, label, colour, marker, line style)
# colours as in r2r3_losses_vs_quality (one hue, darker with lambda); 8x projections: the same colour, dashed
CAUSAL = (("P_seqflow_lam0.11", "λ = 0.11", "#EB6834", "o", "-"), ("L_seqflow_lam1.25", "λ = 1.25", "#A8401C", "s", "-"),
          ("L_seqflow_lam2", "λ = 2", "#6E2A12", "D", "-"),
          ("L_seqflow_lam2_proj8192", "λ = 2, 8× projections", "#6E2A12", "D", "--"))
# the paper's Fig. 4: full training at lambda 0.11 and 2 with 1,024 and 8,192 projections, and the noise-matched control
# lambda 1.25 (1,024 projections, first 35k steps)
PAPER = (("P_seqflow_lam0.11", "λ = 0.11", "#EB6834", "o", "-"),
         ("F_seqflow_lam0.11_proj8192", "λ = 0.11, 8× proj.", "#EB6834", "o", "--"),
         ("L_seqflow_lam1.25", "λ = 1.25 (35k steps)", "#A8401C", "s", "-"),
         ("L_seqflow_lam2", "λ = 2", "#6E2A12", "D", "-"),
         ("F_seqflow_lam2_proj8192", "λ = 2, 8× proj.", "#6E2A12", "D", "--"))
FULL = (("P_seqflow_lam0.11", "λ = 0.11", "#EB6834", "o", "-"),
        ("F_seqflow_lam0.11_proj8192", "λ = 0.11, 8× projections", "#EB6834", "o", "--"),
        ("L_seqflow_lam2", "λ = 2", "#6E2A12", "D", "-"),
        ("F_seqflow_lam2_proj8192", "λ = 2, 8× projections", "#6E2A12", "D", "--"))
# panel titles: one line (full width) and two lines (one column); metric names as in r2r3_losses_vs_quality
NOISE_T = ("(a) λ × SIGReg gradient noise (↓)", "(a) λ × SIGReg gradient\nnoise (↓)")
Q = (("(b) block angle, probe $R^2$ (↑)", "(b) block angle,\nprobe $R^2$ (↑)", lambda r: r["probe"]["angle"]),
     ("(c) agent position, probe $R^2$ (↑)", "(c) agent position,\nprobe $R^2$ (↑)", lambda r: r["probe"]["agent"]),
     ("(d) shuffled / true-action error (↑)", "(d) shuffled / true-action\nerror (↑)",
      lambda r: r["rollout"]["h1"]["shufA_ratio"]))


def jl(p):
    return [json.loads(x) for x in open(p)] if p.exists() else []


def load(run, limit, start=0):
    d = REPO / "v2/runs" / run
    if not d.exists():
        print(f"missing {d}")
        return None
    a = json.loads((d / "args.json").read_text())
    ev = jl(d / "eval.jsonl")
    if (d / "result.json").exists():
        end = min(a["steps"], a["stop_after"] + 1) if a.get("stop_after") else a["steps"]
        ev.append({"it": end, **json.loads((d / "result.json").read_text())})
    th = [r for r in jl(d / "theory.jsonl") if "error" not in r]
    if not th:  # finals trained without in-training theory rows: the checkpoint measurements
        ck = REPO / "v2/runs/lambda_theory/ckpt"
        for p in ck.glob(f"{run}_step*.json"):
            th.append({"it": int(p.stem.rsplit("_step", 1)[1]), **json.loads(p.read_text())})
        if (ck / f"{run}.json").exists():
            th.append({"it": a["steps"], **json.loads((ck / f"{run}.json").read_text())})
    e = REPO / "v2/runs" / run.replace("P_", "E_", 1)  # a final's first 35k steps, retrained with early evaluations
    if run.startswith("P_") and e.exists() and ev:
        first = min(r["it"] for r in ev)
        ev += [r for r in jl(e / "eval.jsonl") if r["it"] < first]
        th += [r for r in jl(e / "theory.jsonl") if "error" not in r and r["it"] < first]
    th = [r for r in th if r.get("grad", {}).get("sigreg_noise") is not None]
    ev = [r for r in sorted(ev, key=lambda r: r["it"]) if start <= r["it"] <= limit]
    th = [r for r in sorted(th, key=lambda r: r["it"]) if start <= r["it"] <= limit]
    return ev, th


def make(runs, limit, xmin, xmax, fig_name, tab_name, note, start=0, column=False, linear=False):
    data = {r[0]: load(r[0], limit, start) for r in runs}
    if column:  # one text column (3.5 in): 2 x 2 panels
        fig, ax = plt.subplots(2, 2, figsize=(3.5, 3.75))
        ax = ax.ravel()
    else:
        fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.9))
    for run, lab, col, mk, ls in runs:
        if data.get(run) is None:
            continue
        ev, th = data[run]
        kw = dict(color=col, marker=mk, ms=2.8, mfc=col if ls == "--" else "white", mew=0.7, ls=ls, label=lab)
        if th:
            ax[0].plot([r["it"] for r in th], [r["lam"] * r["grad"]["sigreg_noise"] for r in th], **kw)
        for a, (*_, f) in zip(ax[1:], Q):
            a.plot([r["it"] for r in ev], [f(r) for r in ev], **kw)
    ax[0].set(title=NOISE_T[column], yscale="log")
    for a, q in zip(ax[1:], Q):
        a.set(title=q[1 if column else 0])
    ax[3].set_yscale("log")
    ax[3].axhline(1.0, color=MUTED, lw=0.8, ls=":")  # 1 = the prediction ignores the action
    for a in ax:
        if linear:  # the causal test spans 2k-35k steps: a linear axis with labelled ticks
            a.set_xlim(0, xmax)
            a.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
        else:
            a.set_xscale("log")
            a.set_xlim(xmin, xmax)
        a.set_xlabel("training step")
    h, l = ax[1].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.8, h_pad=0.6)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2 if column else 4)
    for ext in ("pdf", "png"):
        fig.savefig(REPO / f"paper/figs/v2/{fig_name}.{ext}", dpi=200)
    print(f"wrote paper/figs/v2/{fig_name}.{{pdf,png}}")

    rows = []
    for run, *_ in runs:
        if data.get(run) is None:
            continue
        ev, th = data[run]
        for r in ev:
            t = next((x for x in th if abs(x["it"] - r["it"]) <= 2), None)
            rows.append({"run": run, "step": r["it"], "angle_R2": round(r["probe"]["angle"], 4),
                         "agent_R2": round(r["probe"]["agent"], 4), "block_R2": round(r["probe"]["block"], 4),
                         "effrank": round(r["effrank"], 2),
                         "shufA_ratio_h1": round(r["rollout"]["h1"]["shufA_ratio"], 3),
                         "copy_ratio_h1": round(r["rollout"]["h1"]["copy_ratio"], 4),
                         "lam_x_sigreg_noise": round(t["lam"] * t["grad"]["sigreg_noise"], 4) if t else None,
                         "pred_grad_rms": round(t["grad"]["pred_rms"], 4) if t else None})
    if rows:
        keys = list(rows[0])
        dst = REPO / f"v2/paper_data/{tab_name}"
        with open(dst.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        md += ["| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |" for r in rows]
        md += ["", note]
        dst.with_suffix(".md").write_text("\n".join(md) + "\n")
        print("\n".join(md))


# the causal-test arms were evaluated from step 2,000: every arm is shown over the same steps (2k to 35k)
make(PAPER, 10 ** 9, 200, 2e5, "r2_noise", "pusht_r2_noise",
     "SIGReg-gradient noise and R2 (the paper's Fig. 4): lambda 0.11 and 2 over the full 10 epochs, each with 1,024 SIGReg "
     "projections (the finals) and 8,192 (same expected objective, less gradient noise; experiments/v2/noise_full.sh), "
     "and lambda 1.25 with 1,024 over the first 35,000 steps (about lambda 2 + 8,192's noise level; "
     "experiments/v2/r2_noise.sh).", column=True)
make(CAUSAL, 36000, 0, 37000, "r2_noise_causal", "pusht_r2_noise_causal",
     "Causal test of the R2 mechanism (experiments/v2/r2_noise.sh): the first 35,000 steps of the 10-epoch schedule. "
     "lambda 2 with 8,192 SIGReg projections has lambda 2's expected objective and roughly the gradient noise of lambda "
     "1.25 with 1,024; if noise causes R2 it should track lambda 1.25, otherwise lambda 2.", start=2000, column=True,
     linear=True)
make(FULL, 10 ** 9, 200, 2e5, "r2_noise_full", "pusht_r2_noise_full",
     "SIGReg-gradient noise over full training (experiments/v2/noise_full.sh): lambda 0.11 and 2, each with 1,024 SIGReg "
     "projections (the finals) and with 8,192 (same expected objective, less gradient noise), 10 epochs.")
