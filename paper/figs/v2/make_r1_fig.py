"""Figure and table: global collapse (R1) at LeWM's scale. seq-flow on LeWM's Push-T data at SIGReg weights 0.0001,
0.001, 0.01 and 0.11, the screen's command and schedule, the first 3,000 steps (experiments/v2/r1_pusht.sh, 2080 Ti,
float32). (a) latent standard deviation per dimension, (b) SIGReg statistic, against the training step.
Data: v2/runs/R1_seqflow_lam<lambda>/{log.jsonl,result.json}.
Outputs: paper/figs/v2/r1_collapse.{pdf,png}, v2/paper_data/pusht_r1.{csv,md}.
usage, from the repository root: python paper/figs/v2/make_r1_fig.py"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LAMS = ("0.0001", "0.001", "0.01", "0.11")
COLS = ("#F2A77D", "#EB6834", "#B9471F", "#6E2A12")  # one hue (seq-flow), light -> dark with lambda
STYLES = ("none", "--", "-", "-")  # the two collapsing runs overlap: 0.0001 as open markers drawn on top
MARK = ("o", None, None, None)
ORDER = (1, 0, 2, 3)  # draw 0.001 before 0.0001
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42})

runs = {}
for lam in LAMS:
    d = REPO / f"v2/runs/R1_seqflow_lam{lam}"
    if not (d / "log.jsonl").exists():
        print(f"missing {d}")
        continue
    rec = [r for r in (json.loads(x) for x in open(d / "log.jsonl")) if "z_std" in r]
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    runs[lam] = (rec, res)

fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.9))
handles = {}
for k in ORDER:
    lam, col, ls, mk = LAMS[k], COLS[k], STYLES[k], MARK[k]
    if lam not in runs:
        continue
    rec = runs[lam][0]
    it = [r["it"] for r in rec]
    kw = dict(color=col, ls=ls, marker=mk, ms=3.2, mfc="none", mew=0.9, markevery=2, zorder=3 if mk else 2)
    handles[k], = ax[0].plot(it, [r["z_std"] for r in rec], label=f"$\\lambda$ = {lam}", **kw)
    ax[1].plot(it, [r["sigreg"] for r in rec], **kw)
ax[0].set(xlabel="training step", ylabel="latent std (↑; 1 healthy)", title="(a) latent spread", ylim=(0, None))
ax[1].set(xlabel="training step", ylabel="SIGReg statistic (↓)", title="(b) SIGReg statistic", yscale="log")
for a in ax:
    a.set_xticks([0, 1000, 2000, 3000], ["0", "1k", "2k", "3k"])
hs = [handles[k] for k in range(len(LAMS)) if k in handles]
fig.legend(hs, [h.get_label() for h in hs], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
           handlelength=1.6, columnspacing=1.0)
fig.tight_layout(w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(REPO / f"paper/figs/v2/r1_collapse.{ext}", dpi=200)
print("wrote paper/figs/v2/r1_collapse.{pdf,png}")

rows = []
for lam in LAMS:
    if lam not in runs:
        continue
    rec, res = runs[lam]
    last = rec[-1]
    pr = res.get("probe", {})
    rows.append({"lambda": lam, "step": last["it"], "latent_std": round(last["z_std"], 4),
                 "sigreg": round(last["sigreg"], 3), "pred_loss": round(last["pred"], 5),
                 "effective_rank": round(res["effrank"], 2) if "effrank" in res else None,
                 "probe_agent_R2": round(pr["agent"], 4) if "agent" in pr else None,
                 "probe_block_R2": round(pr["block"], 4) if "block" in pr else None,
                 "probe_angle_R2": round(pr["angle"], 4) if "angle" in pr else None})
if rows:
    dst = REPO / "v2/paper_data/pusht_r1"
    with open(dst.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |" for r in rows]
    md += ["", "R1 at LeWM's scale: seq-flow on LeWM's Push-T data, the screen's command and learning-rate schedule "
           "(2 epochs), stopped after 3,000 steps (experiments/v2/r1_pusht.sh; 2080 Ti, float32, activation "
           "checkpointing). Latent std, SIGReg statistic and prediction loss: the last logged training step; effective "
           "rank (RankMe) and linear probes: the evaluation at the end of the run."]
    dst.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
