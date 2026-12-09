"""Paper figures and tables for the teleport lambda screen (LeWM vs seq-flow, 2 epochs each).

Reads: probe results  v2/probes/teleport/*.json            (fmjepa/probe_eval_teleport.py)
       LeWM curves    v2/runs/teleport/tele_lewm_lam*/csv_logs/version_*/metrics.csv  (CSVLogger, lewm_csvlogger.patch)
       seq-flow       v2/runs/teleport/T_seqflow_lam*/log.jsonl (train every 100 steps, val_* every --val_every)
Writes: paper/figs/v2/teleport/{train_curves,lambda_probes,lambda_branching}.{pdf,png}
        v2/paper_data/teleport/{screen_table.csv,screen_table.md,train_curves.csv}
Style: LeWM #2A78D6, seq-flow #EB6834; lambda on a light-to-dark ramp of the arm's hue; thin lines, light grid,
one y-axis per panel, a legend whenever a panel has 2+ series.
usage: teleport_screen_figs.py [REPO_ROOT]
"""
import csv
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
FIG, TAB = R / "paper/figs/v2/teleport", R / "v2/paper_data/teleport"
BASE = {"LeWM": "#2A78D6", "seq-flow": "#EB6834"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "pdf.fonttype": 42})


def ramp(arm, n):  # light -> dark in the arm's hue
    c = np.array(to_rgb(BASE[arm]))
    w = np.linspace(0.62, 0.0, n) if n > 1 else [0.0]
    return [tuple(c * (1 - t) + t) for t in w]


def lam_of(s):
    return float(re.findall(r"lam([0-9.]+)", s)[-1].rstrip("."))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def curves():
    """{arm: {lam: {"train": (steps, pred, sigreg), "val": (steps, pred, sigreg)}}}"""
    out = {"LeWM": {}, "seq-flow": {}}
    for d in sorted(glob.glob(str(R / "v2/runs/teleport/tele_lewm_lam*"))):
        files = sorted(glob.glob(f"{d}/csv_logs/version_*/metrics.csv")) or \
            sorted(glob.glob(f"{d}/lightning_logs/version_*/metrics.csv"))
        if not files:
            continue
        rows = list(csv.DictReader(open(files[-1])))
        cols = rows[0].keys() if rows else []

        def pick(split, key):  # Lightning names (train/, val/) or stable-pretraining's Manager names (fit/, validate/)
            pre = {"train": ("train/", "fit/"), "val": ("val/", "validate/")}[split]
            cand = [c for c in cols if c.startswith(pre) and key in c]
            cand.sort(key=lambda c: (not c.endswith("_epoch") if split == "val" else c.endswith("_epoch")))
            return cand[0] if cand else None
        rec = {}
        for split in ("train", "val"):
            cp, cs = pick(split, "pred_loss"), pick(split, "sigreg_loss")
            if cp is None:
                continue
            pts = [(int(float(r["step"])), float(r[cp]), float(r[cs]) if cs and r.get(cs) else np.nan)
                   for r in rows if r.get(cp) not in (None, "")]
            if pts:
                rec[split] = tuple(np.array(v) for v in zip(*pts))
        out["LeWM"][lam_of(d)] = rec
    for d in sorted(glob.glob(str(R / "v2/runs/teleport/T_seqflow_lam*"))):
        f = Path(d) / "log.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(line) for line in open(f) if line.strip()]
        tr = [(r["it"], r["pred"], r["sigreg"]) for r in recs if "pred" in r]
        va = [(r["it"], r["val_pred"], r["val_sigreg"]) for r in recs if "val_pred" in r]
        out["seq-flow"][lam_of(d)] = {k: tuple(np.array(v) for v in zip(*pts)) for k, pts in (("train", tr), ("val", va)) if pts}
    return out


def fig_curves(C):
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), constrained_layout=True)
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / "train_curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "lambda", "split", "step", "pred_loss", "sigreg"])
        for i, arm in enumerate(("LeWM", "seq-flow")):
            lams = sorted(C[arm])
            for lam, col in zip(lams, ramp(arm, len(lams))):
                for split, ls in (("train", "-"), ("val", "--")):
                    if split not in C[arm][lam]:
                        continue
                    s, p, g = C[arm][lam][split]
                    lab = f"λ={lam:g}" if split == "train" else None
                    ax[i, 0].plot(s, p, ls, color=col, label=lab, lw=0.9 if split == "train" else 1.3)
                    ax[i, 1].plot(s, g, ls, color=col, label=lab, lw=0.9 if split == "train" else 1.3)
                    for a, b, c in zip(s, p, g):
                        w.writerow([arm, lam, split, int(a), float(b), float(c)])
            ax[i, 0].set_yscale("log")
            ax[i, 0].set_ylabel(f"{arm}\nprediction loss" if arm == "LeWM" else f"{arm}\nflow (x-pred) loss")
            ax[i, 1].set_ylabel("SIGReg statistic")
            ax[i, 1].set_yscale("log")
            for a in ax[i]:
                if lams:
                    a.legend(frameon=False, title="solid train, dashed val", title_fontsize=6, ncol=2)
    for a in ax[1]:
        a.set_xlabel("training step")
    save(fig, "train_curves")


def load_probes():
    P = [json.load(open(f)) for f in sorted(glob.glob(str(R / "v2/probes/teleport/*.json")))]
    return {arm: sorted([p for p in P if p["arm"] == arm], key=lambda p: p["lambda"]) for arm in ("LeWM", "seq-flow")}


def fig_probes(P):
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.3), layout="constrained")
    for arm in ("LeWM", "seq-flow"):
        if not P[arm]:
            continue
        lam = [p["lambda"] for p in P[arm]]
        # R^2 is within 1e-4 of 1 for every model, so plot the deficit 1 - R^2 on a log axis
        ax[0].plot(lam, [1 - p["score"] for p in P[arm]], "o-", color=BASE[arm], ms=3, label=arm)
        ax[1].plot(lam, [1 - p["r2_ordinary"] for p in P[arm]], "o-", color=BASE[arm], ms=3, label=f"{arm}, ordinary")
        ax[1].plot(lam, [1 - p["r2_landing"] for p in P[arm]], "s--", color=BASE[arm], ms=3, label=f"{arm}, landing")
        ax[2].plot(lam, [p["err_landing"] for p in P[arm]], "s--", color=BASE[arm], ms=3, label=f"{arm}, landing")
        ax[2].plot(lam, [p["err_ordinary"] for p in P[arm]], "o-", color=BASE[arm], ms=3, label=f"{arm}, ordinary")
    ax[0].set_ylabel("1 − probe score (mean R²)")
    ax[1].set_ylabel("1 − position R²")
    ax[2].set_ylabel("position error (units; cell = 4)")
    ax[0].set_yscale("log")
    ax[1].set_yscale("log")
    for a in ax:
        lam_ticks(a, P)
    ax[0].legend(frameon=False)  # arms only
    h, l = ax[1].get_legend_handles_labels()  # arm x frame type, shared by panels 2-3
    fig.legend(h, l, loc="outside right center", frameon=False)
    save(fig, "lambda_probes")


def lam_ticks(a, P):  # log x-axis with ticks exactly at the screened lambdas (no overlapping minor labels)
    lams = sorted({p["lambda"] for arm in P for p in P[arm]})
    a.set_xscale("log")
    a.set_xticks(lams)
    a.set_xticklabels([f"{x:g}" for x in lams])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("SIGReg weight λ")


def fig_branching(P):
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.3), layout="constrained")
    for arm in ("LeWM", "seq-flow"):
        if not P[arm]:
            continue
        lam = [p["lambda"] for p in P[arm]]
        for m, ls, mk in (("masked", "-", "o"), ("unmasked", ":", "^")):
            b = [p["branching"][m] for p in P[arm]]
            kw = dict(color=BASE[arm], ms=3, label=f"{arm}, {m}")
            ax[0].plot(lam, [x["valid"] for x in b], mk + ls, **kw)
            ax[1].plot(lam, [x["windows_2plus_exits"] for x in b], mk + ls, **kw)
            ax[2].plot(lam, [x["es_ratio"] for x in b], mk + ls, **kw)
    ax[0].set_ylabel("valid fraction (≤2 units of an exit)")
    ax[1].set_ylabel("windows with ≥2 exits hit")
    ax[2].set_ylabel("energy score / copy baseline")
    for a in ax:
        lam_ticks(a, P)
    h, l = ax[0].get_legend_handles_labels()  # one shared legend outside the panels (no overlap with data)
    fig.legend(h, l, loc="outside right center", frameon=False)
    save(fig, "lambda_branching")


def tables(P):
    TAB.mkdir(parents=True, exist_ok=True)
    head = ["arm", "lambda", "score", "r2_ordinary", "r2_landing", "err_ordinary", "err_landing", "valid_masked",
            "coverage_masked", "windows_2plus_masked", "es_masked", "valid_unmasked", "chosen"]
    rows = []
    for arm in ("LeWM", "seq-flow"):
        best = max(P[arm], key=lambda p: p["score"])["lambda"] if P[arm] else None
        for p in P[arm]:
            bm, bu = p["branching"]["masked"], p["branching"]["unmasked"]
            rows.append([arm, p["lambda"], p["score"], p["r2_ordinary"], p["r2_landing"], p["err_ordinary"],
                         p["err_landing"], bm["valid"], bm["coverage_mean"], bm["windows_2plus_exits"], bm["es_ratio"],
                         bu["valid"], "yes" if p["lambda"] == best else ""])
    with open(TAB / "screen_table.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    (TAB / "screen_table.md").write_text("\n".join(md) + "\n")
    return rows


if __name__ == "__main__":
    fig_curves(curves())
    P = load_probes()
    fig_probes(P)
    fig_branching(P)
    for r in tables(P):
        print(r)
    print("figures ->", FIG, "| tables ->", TAB)
