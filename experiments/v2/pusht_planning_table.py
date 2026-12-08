"""Push-T planning results (LeWM's eval.py and protocol: 50 starts drawn with seed 42, goal 25 steps ahead, budget 50,
CEM 300 samples x 30 iterations, horizon 5) for the official LeWM and our lambda-0.11 finals, from the eval logs
(eval.py prints its metrics dict: success_rate and the per-start successes, in the same start order for every model).
Writes v2/paper_data/pusht_planning.{csv,md} (success, Wilson 95% interval, paired comparison with LeWM on the same
starts: starts only one of the two solved, exact McNemar p) and paper/figs/v2/pusht_planning.{pdf,png}.
usage: pusht_planning_table.py LOG_DIR [STEM]   (reads LOG_DIR/plan_<model>.log; STEM default pusht_planning, the
500-start job writes pusht_planning_500)
"""
import csv
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS = (("official", "LeWM (official)", "#2A78D6"), ("P_seqflow_lam0.11", "seq-flow, λ = 0.11", "#EB6834"),
          ("P_dfseqflow_lam0.11", "seq-flow + DF, λ = 0.11", "#1BAF7A"))
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})


def parse(path):
    """(success_rate, [per-start success]) from the last metrics dict in an eval.py log, or None"""
    if not path.exists():
        return None
    t = path.read_text(errors="replace")
    i = t.rfind("'success_rate'")
    if i < 0:
        return None
    rate = float(re.search(r"'success_rate':\s*([0-9.]+)", t[i:]).group(1))
    j = t.find("array(", i)
    k = t.find(")", j)
    succ = [s == "True" for s in re.findall(r"True|False", t[j:k])] if j >= 0 else []
    return rate, succ


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):  # exact two-sided test on the discordant starts
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    logs = Path(sys.argv[1])
    stem = sys.argv[2] if len(sys.argv) > 2 else "pusht_planning"
    res = {m: parse(logs / f"plan_{m}.log") for m, _, _ in MODELS}
    ref = res.get("official")
    rows = []
    for m, lab, _ in MODELS:
        r = res[m]
        if r is None:
            print(f"{m}: no result in {logs}/plan_{m}.log")
            continue
        rate, s = r
        n, k = len(s), sum(s)
        lo, hi = wilson(k, n)
        b = c = None
        if ref is not None and m != "official" and len(ref[1]) == n:
            b = sum(x and not y for x, y in zip(s, ref[1]))  # this model solved, LeWM did not
            c = sum(y and not x for x, y in zip(s, ref[1]))  # LeWM solved, this model did not
        rows.append([m, lab, rate, k, n, round(100 * lo, 1), round(100 * hi, 1), b, c,
                     None if b is None else round(mcnemar(b, c), 4), "".join("1" if x else "0" for x in s)])
        print(f"{lab:26s} success {rate:.1f}% ({k}/{n}), Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]"
              + ("" if b is None else f" | vs LeWM: only this {b}, only LeWM {c}, McNemar p {mcnemar(b, c):.3f}"))
    if not rows:
        return
    head = ["model", "label", "success_rate", "successes", "starts", "wilson95_lo", "wilson95_hi",
            "only_this_solved", "only_lewm_solved", "mcnemar_p", "per_start_success"]
    tab = ROOT / "v2/paper_data"
    tab.mkdir(parents=True, exist_ok=True)
    with open(tab / f"{stem}.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)
    md = ["| model | success | 95% interval | only this solved | only LeWM solved | McNemar p |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r[1]} | {r[2]:.1f}% ({r[3]}/{r[4]}) | [{r[5]}, {r[6]}] | {'' if r[7] is None else r[7]} | "
                  f"{'' if r[8] is None else r[8]} | {'' if r[9] is None else r[9]} |")
    md.append(f"\nLeWM's eval.py and protocol (external/le-wm/config/eval/pusht.yaml): {rows[0][4]} starts (seed 42), goal 25 steps "
              "ahead, budget 50, CEM 300 x 30, horizon 5, receding horizon 5; the same starts for every model.")
    (tab / f"{stem}.md").write_text("\n".join(md) + "\n")

    col = {m: c for m, _, c in MODELS}
    fig, ax = plt.subplots(figsize=(3.4, 2.3), layout="constrained")
    for i, r in enumerate(rows):
        ax.bar(i, r[2], width=0.6, color=col[r[0]], edgecolor="white", linewidth=1.0)
        ax.errorbar(i, r[2], yerr=[[r[2] - r[5]], [r[6] - r[2]]], color=INK, lw=0.9, capsize=2.5)
        ax.text(i, r[6] + 1.5, f"{r[3]}/{r[4]}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[1].replace(", ", "\n") for r in rows])
    ax.set_ylabel("planning success (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    fig_dir = ROOT / "paper/figs/v2"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"{stem}.{ext}")
    print("wrote", tab / f"{stem}.csv", "and", fig_dir / f"{stem}.png")


if __name__ == "__main__":
    main()
