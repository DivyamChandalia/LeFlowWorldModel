"""Figure: dimensional collapse (R3) on Push-T at LeWM's scale. seq-flow and DF seq-flow trained for 10 epochs at
lambda 0.04 and 0.11, over training: (a) effective rank (RankMe) of the latents; (b) linear-probe R^2 of the block angle.
Data: v2/paper_data/pusht_final_lam0.04_eval_over_training.csv, v2/paper_data/pusht_final_lam0.11_eval_over_training.csv.
usage, from the repository root: python paper/figs/v2/make_lambda_fig.py"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
FLOW, DF = "#EB6834", "#1BAF7A"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42})

rows = []
for lam in ("0.04", "0.11"):
    with open(REPO / f"v2/paper_data/pusht_final_lam{lam}_eval_over_training.csv") as f:
        rows += [dict(r, lam=lam) for r in csv.DictReader(f)]

ARMS = (("P_seqflow", "seq-flow", FLOW, "o"), ("P_dfseqflow", "DF seq-flow", DF, "s"))
LS = {"0.04": "--", "0.11": "-"}
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75))
for pre, _, col, mk in ARMS:
    for lam, ls in LS.items():
        pts = sorted((float(r["epoch"]), r) for r in rows if r["run"] == f"{pre}_lam{lam}")
        ep = [p[0] for p in pts]
        ax[0].plot(ep, [float(p[1]["effective_rank"]) for p in pts], color=col, ls=ls, marker=mk, ms=2.5)
        ax[1].plot(ep, [float(p[1]["probe_angle_R2"]) for p in pts], color=col, ls=ls, marker=mk, ms=2.5)
ax[0].set(title="(a) effective rank (of 192)", ylim=(40, 105))
ax[1].set(title="(b) block angle, linear probe $R^2$", ylim=(0.35, 0.95))
for a in ax:
    a.set_xlabel("epoch")
    a.set_xticks([2.5, 5, 7.5, 10], ["2.5", "5", "7.5", "10"])
handles = [Line2D([], [], color=c, marker=m, ms=2.5, label=n) for _, n, c, m in ARMS]
handles += [Line2D([], [], color=INK, ls=LS[l], label=f"$\\lambda$ = {l}") for l in LS]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, handlelength=1.8,
           columnspacing=1.0)
fig.tight_layout(w_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(REPO / f"paper/figs/v2/lambda_tradeoff.{ext}", dpi=200)
print("wrote paper/figs/v2/lambda_tradeoff.{pdf,png}")
