"""Figure and table: the logged losses fall while the model learns less (R2: large SIGReg weight, R3: small).
seq-flow on LeWM's Push-T data, 10 epochs (139,330 steps), one command and learning-rate schedule: the finals at SIGReg
weights 0.04 (R3) and 0.11 (P_seqflow_lam*, jobs laugh-tale / impel-down) and the R2 runs at 0.5 and 2
(L_seqflow_lam*, experiments/v2/lambda_r2r3.sh), evaluated at 250, 500, 2k, 8k, 20k, 35k, 70k, 105k and the end (the
finals before 35k from reruns of their first 35k steps, E_seqflow_lam*, experiments/v2/noise_full.sh).
Top: the two logged losses on fixed validation windows. Bottom: what the model holds (linear-probe R^2 of the block
angle, effective rank of the latents, error with shuffled actions / error with the true actions, one step ahead).
Data: v2/runs/{P,L}_seqflow_lam<lambda>/{args.json,log.jsonl,eval.jsonl,result.json}.
Outputs: paper/figs/v2/r2r3_losses_vs_quality.{pdf,png}, v2/paper_data/pusht_r2r3.{csv,md}.
usage, from the repository root: python paper/figs/v2/make_r2r3_fig.py"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
LAMS = ("0.04", "0.11", "0.5", "2")
RUN = {"0.04": "P_seqflow_lam0.04", "0.11": "P_seqflow_lam0.11", "0.5": "L_seqflow_lam0.5", "2": "L_seqflow_lam2"}
# the finals were evaluated from 35k steps on; their first 35k steps were retrained (same command and seed) with the R2
# runs' early evaluations (experiments/v2/noise_full.sh): those runs supply the evaluations before 35k
EARLY = {"0.04": "E_seqflow_lam0.04", "0.11": "E_seqflow_lam0.11"}
COLS = ("#F2A77D", "#EB6834", "#B9471F", "#6E2A12")  # one hue (seq-flow), light -> dark with lambda
MARKS = ("o", "s", "^", "D")
USED = "0.11"  # the Push-T weight of the paper's models: drawn thicker
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42})


def load(lam):
    d = REPO / f"v2/runs/{RUN[lam]}"
    if not (d / "log.jsonl").exists():
        print(f"missing {d}")
        return None
    rows = [json.loads(x) for x in open(d / "log.jsonl")]
    val = [r for r in rows if "val_pred" in r]
    ev = [json.loads(x) for x in open(d / "eval.jsonl")] if (d / "eval.jsonl").exists() else []
    if (d / "result.json").exists():
        steps = json.loads((d / "args.json").read_text())["steps"]
        ev.append({"it": steps, **json.loads((d / "result.json").read_text())})
    e = REPO / f"v2/runs/{EARLY.get(lam, '-')}"
    if ev and (e / "eval.jsonl").exists():
        first = min(r["it"] for r in ev)
        early = [json.loads(x) for x in open(e / "eval.jsonl")]
        ev += [r for r in early if r["it"] < first]
        if (e / "result.json").exists():  # reproducibility: the rerun's 35k evaluation against the final's
            r, o = json.loads((e / "result.json").read_text()), next(x for x in ev if x["it"] == first)
            print(f"lambda {lam}: rerun vs final at {first}: angle {r['probe']['angle']:.3f} / {o['probe']['angle']:.3f}, "
                  f"agent {r['probe']['agent']:.3f} / {o['probe']['agent']:.3f}, effrank {r['effrank']:.1f} / "
                  f"{o['effrank']:.1f}, shuffle {r['rollout']['h1']['shufA_ratio']:.2f} / "
                  f"{o['rollout']['h1']['shufA_ratio']:.2f}")
    return val, sorted(ev, key=lambda r: r["it"])


QUAL = (("block angle, probe $R^2$ (↑)", lambda r: r["probe"]["angle"]),
        ("error / copy-last error (↓)", lambda r: r["rollout"]["h1"]["copy_ratio"]),
        ("shuffled / true-action error (↑)", lambda r: r["rollout"]["h1"]["shufA_ratio"]))
runs = {lam: load(lam) for lam in LAMS}
runs = {k: v for k, v in runs.items() if v is not None}

fig = plt.figure(figsize=(7.0, 3.6))
gs = fig.add_gridspec(2, 6, hspace=0.55, wspace=1.4)
ax_l = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])]
ax_q = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3)]
handles = []
for k, lam in enumerate(LAMS):
    if lam not in runs:
        continue
    val, ev = runs[lam]
    kw = dict(color=COLS[k], marker=MARKS[k], ms=2.6, mew=0.6, mfc="white", lw=2.2 if lam == USED else 1.2)
    lab = f"$\\lambda$ = {lam}" + (" (used)" if lam == USED else "")
    # the logged losses: one point per 1,000 steps, markers spaced evenly along the line
    h, = ax_l[0].plot([r["it"] + 1 for r in val], [r["val_pred"] for r in val], label=lab, markevery=0.09, **kw)
    handles.append(h)
    ax_l[1].plot([r["it"] + 1 for r in val], [r["val_sigreg"] for r in val], markevery=0.09, **kw)
    for a, (_, f) in zip(ax_q, QUAL):
        pts = [(r["it"], f(r)) for r in ev]
        a.plot([p[0] for p in pts], [p[1] for p in pts], **kw)
ax_l[0].set(title="(a) logged prediction loss, validation (↓)", yscale="log")
ax_l[1].set(title="(b) logged SIGReg statistic, validation (↓)", yscale="log")
for i, (a, (lab, _)) in enumerate(zip(ax_q, QUAL)):
    a.set(title=f"({'cde'[i]}) {lab}")
ax_q[1].set_yscale("log")
ax_q[1].axhline(1.0, color=MUTED, lw=0.8, ls=":")  # 1 = no better than copying the last latent
ax_q[2].set_yscale("log")
ax_q[2].axhline(1.0, color=MUTED, lw=0.8, ls=":")  # 1 = the prediction ignores the action
for a in ax_l:  # validation losses are logged from step 1,000
    a.set_xscale("log")
    a.set_xlim(800, 2e5)
    a.set_xlabel("training step")
for a in ax_q:  # evaluations from step 250
    a.set_xscale("log")
    a.set_xlim(200, 2e5)
    a.set_xlabel("training step")
fig.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
           handlelength=1.6, columnspacing=1.2)
for ext in ("pdf", "png"):
    fig.savefig(REPO / f"paper/figs/v2/r2r3_losses_vs_quality.{ext}", dpi=200)
print("wrote paper/figs/v2/r2r3_losses_vs_quality.{pdf,png}")

# table: logged losses (first validation point -> last) and model quality (best during training -> end)
rows = []
for lam in LAMS:
    if lam not in runs:
        continue
    val, ev = runs[lam]
    row = {"lambda": lam, "val_pred_first": round(val[0]["val_pred"], 5) if val else None,
           "val_pred_last": round(val[-1]["val_pred"], 5) if val else None,
           "val_sigreg_first": round(val[0]["val_sigreg"], 3) if val else None,
           "val_sigreg_last": round(val[-1]["val_sigreg"], 3) if val else None}
    for key, f in (("angle_R2", QUAL[0][1]), ("effrank", lambda r: r["effrank"]), ("shufA_ratio_h1", QUAL[2][1]),
                   ("agent_R2", lambda r: r["probe"]["agent"]), ("block_R2", lambda r: r["probe"]["block"]),
                   ("copy_ratio_h1", QUAL[1][1])):
        if not ev:
            continue
        best = max(ev, key=f) if key != "copy_ratio_h1" else min(ev, key=f)
        row[f"{key}_best"] = round(f(best), 4)
        row[f"{key}_best_step"] = best["it"]
        row[f"{key}_end"] = round(f(ev[-1]), 4)
    rows.append(row)
if rows:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    dst = REPO / "v2/paper_data/pusht_r2r3"
    with open(dst.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("" if r.get(k) is None else str(r[k]) for k in keys) + " |" for r in rows]
    md += ["", "R2 and R3 at LeWM's scale: seq-flow on LeWM's Push-T data, 10 epochs, one command and learning-rate "
           "schedule; 0.04 and 0.11 are the Push-T finals, 0.5 and 2 the R2 runs (experiments/v2/lambda_r2r3.sh; H100, "
           "bf16). Losses: "
           "fixed validation windows every 1,000 steps, first and last. Quality: linear probes, effective rank (RankMe), "
           "one-step copy ratio and shuffled-action ratio at the step where each was best (copy ratio: lowest) and at "
           "the end of training."]
    dst.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
