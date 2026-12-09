"""Paper figures and tables for the final teleport models (10 epochs): LeWM (its own train.py, lambda 0.13), seq-flow
and DF seq-flow at every lambda with finished final runs (0.02: job gear-fifth; 0.16: the user's call after the 0.02
models stopped branching with longer training), drawn only from saved run files (no training, no GPU).

Reads: LeWM curves      v2/runs/teleport/TF_lewm_lam*/csv_logs/version_*/metrics.csv  (stable-pretraining Manager:
                        fit/* every 50 steps, validate/*_epoch once per epoch on LeWM's 10% window split)
       seq-flow, DF     v2/runs/teleport/TF_{seqflow,dfseqflow}_lam*/log.jsonl (train every 100 steps, val_* every
                        --val_every steps on fixed windows of the same 10% split) and args.json
       probes/branching v2/probes/teleport_final/*.json (fmjepa/probe_eval_teleport.py): LeWM epochs 2..10
                        (<run>_ep<E>.json), seq-flow snapshots <run>_step<N>.json and the final <run>.json
       diagnostic       v2/probes/teleport_trainwin/*.json (the same script with WINDOWS=train: branching on jump
                        windows the models trained on)
Writes, per flow lambda L (LeWM, lambda 0.13, in every set):
         paper/figs/v2/teleport/final_lam<L>_{train_curves,over_training,summary}.{pdf,png}
         v2/paper_data/teleport/final_lam<L>_{table,over_training,train_curves}.csv (+ final_lam<L>_table.md)
       across lambdas: final_lambdas_over_training.{pdf,png} + .csv
       VAL vs TRAIN windows: final_trainwin.{pdf,png} + final_trainwin.{csv,md}
       (the unsuffixed final_* files are job impel-down's lambda-0.02 set, left as they were)
Curves: exponential moving average of the logged training values (alpha 0.05, stated in captions); validation points
are plotted raw. Colours: the paper's: LeWM #2A78D6, seq-flow #EB6834, DF seq-flow #1BAF7A; lambda is a magnitude, so
across lambdas each arm keeps its hue, light (small lambda) -> dark (large lambda), as in the Push-T figures.
usage: teleport_final_figs.py [REPO_ROOT]
"""
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
# TELE_SET=ar5: the decision-rate data (action repeat 5, one row per decision; runs TA5_*, probes *_ar5, outputs ar5_*);
# default: the original OGBench data (runs TF_*, outputs final_*)
AR = os.environ.get("TELE_SET", "") == "ar5"
PFX = "ar5" if AR else "final"
RUNS, PROBES = R / "v2/runs/teleport", R / ("v2/probes/teleport_final" + ("_ar5" if AR else ""))
TRAINWIN = R / ("v2/probes/teleport_trainwin" + ("_ar5" if AR else ""))
FIG, TAB = R / "paper/figs/v2/teleport", R / "v2/paper_data/teleport"
ARMS = ("LeWM", "seq-flow", "DF seq-flow")
FLOWS = ("seq-flow", "DF seq-flow")
COL = {"LeWM": "#2A78D6", "seq-flow": "#EB6834", "DF seq-flow": "#1BAF7A"}
SHADE = {"seq-flow": ("#F5BFA6", "#6E2607"), "DF seq-flow": ("#A8E3CB", "#0B4D35")}  # as experiments/v2/make_figs_v2.py
_P = "TA5_" if AR else "TF_"
GLOB = {"LeWM": f"{_P}lewm_lam*", "seq-flow": f"{_P}seqflow_lam*", "DF seq-flow": f"{_P}dfseqflow_lam*"}
EXITS = ("(1,7) sealed", "(6,1)", "(6,10)")
# branching protocol plotted and tabled as primary: "marginal" = post-jump actions of the conditioning block taken
# from other jump windows (the correct "future actions unknown"; job jaya showed that zeroing them, "masked", reads
# as a (1,7) landing). "masked" stays as secondary columns in the tables.
MODE = "unmasked" if AR else "marginal"  # decision-rate data: every action in a block precedes the jump -> true actions
# energy score plotted: mean ES / mean copy distance (proper; added 2026-12-07). ES/copy (per-window normaliser that depends
# on where the agent landed, improper) stays in the tables as es_ratio.
ES = "es_over_mean_copy"
NAN_B = {"valid": np.nan, "coverage_mean": np.nan, "windows_2plus_exits": np.nan, "es_ratio": np.nan, ES: np.nan,
         "exit_share_tv": np.nan, "exit_share_of_valid": [np.nan] * 3}


def bget(r, mode):  # a protocol's branching dict, NaN placeholders if this evaluation did not compute it
    b = dict(NAN_B)
    b.update({k: v for k, v in r["branching"].get(mode, {}).items() if v is not None})
    return b
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})


def ema(y, a=0.05):
    out, m = [], None
    for v in y:
        m = v if m is None else (1 - a) * m + a * v
        out.append(m)
    return np.array(out)


def lam_of(s):
    return float(re.findall(r"lam([0-9.]+)", s)[-1].rstrip("."))


def same(a, b):
    return abs(a - b) < 1e-9


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def write_csv(name, head, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / f"{name}.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)


def shades(arm, n):  # one hue per arm, light (small lambda) -> dark (large lambda)
    cmap = mcolors.LinearSegmentedColormap.from_list(arm, list(SHADE[arm]))
    return [cmap(x) for x in (np.linspace(0.25, 1.0, n) if n > 1 else [0.6])]


def run_dir(arm, lam=None):
    """finished runs only (seq-flow: result.json; LeWM: copied metrics.csv), of lambda `lam` for the flow arms
    (any lambda if None; LeWM has one), newest if several"""
    done = [Path(d) for d in glob.glob(str(RUNS / GLOB[arm]))
            if ((Path(d) / "result.json").exists() or glob.glob(f"{d}/csv_logs/version_*/metrics.csv"))
            and (lam is None or arm == "LeWM" or same(lam_of(Path(d).name), lam))]
    return max(done, key=lambda d: d.stat().st_mtime) if done else None


def flow_lams():
    return sorted({lam_of(Path(d).name) for arm in FLOWS for d in glob.glob(str(RUNS / GLOB[arm]))
                   if (Path(d) / "result.json").exists()})


def steps_per_epoch():  # the seq-flow runs record it (epochs x steps_per_epoch = steps); LeWM's loader has the same count
    for arm in FLOWS:
        d = run_dir(arm)
        if d and (d / "args.json").exists():
            a = json.load(open(d / "args.json"))
            if a.get("epochs"):
                return a["steps"] / a["epochs"]
    return 13303.0  # 1,702,801 training windows // batch 128


def curves(lam):
    """{arm: {"lam": float, "train": (step, pred, sigreg), "val": (step, pred, sigreg)}} for flow lambda `lam`"""
    out = {}
    d = run_dir("LeWM")
    files = sorted(glob.glob(f"{d}/csv_logs/version_*/metrics.csv")) if d else []
    if files:
        rows = list(csv.DictReader(open(files[-1])))
        rec = {"lam": lam_of(d.name)}
        for split, cp, cs in (("train", "fit/pred_loss", "fit/sigreg_loss"),
                              ("val", "validate/pred_loss_epoch", "validate/sigreg_loss_epoch")):
            pts = [(float(r["step"]), float(r[cp]), float(r[cs])) for r in rows if r.get(cp) not in (None, "")]
            if pts:
                rec[split] = tuple(np.array(v) for v in zip(*pts))
        out["LeWM"] = rec
    for arm in FLOWS:
        d = run_dir(arm, lam)
        if not d or not (d / "log.jsonl").exists():
            continue
        recs = [json.loads(line) for line in open(d / "log.jsonl") if line.strip()]
        rec = {"lam": lam_of(d.name)}
        for split, kp, ks in (("train", "pred", "sigreg"), ("val", "val_pred", "val_sigreg")):
            pts = [(float(r["it"]), float(r[kp]), float(r[ks])) for r in recs if kp in r]
            if pts:
                rec[split] = tuple(np.array(v) for v in zip(*pts))
        out[arm] = rec
    return out


def fig_curves(C, spe, out):
    arms = [a for a in ARMS if a in C]
    if not arms:
        print("no training logs found")
        return
    fig, ax = plt.subplots(2, len(arms), figsize=(2.5 * len(arms) + 0.6, 3.9), layout="constrained", squeeze=False)
    rows = []
    for j, arm in enumerate(arms):
        c = COL[arm]
        for split in ("train", "val"):
            if split not in C[arm]:
                continue
            s, p, g = C[arm][split]
            rows += [[arm, C[arm]["lam"], split, int(a), round(a / spe, 4), float(b), float(e)] for a, b, e in zip(s, p, g)]
            for i, y in enumerate((p, g)):
                if split == "train":
                    ax[i, j].plot(s / spe, ema(y), "-", color=c, lw=1.2, label="train (EMA)")
                else:
                    ax[i, j].plot(s / spe, y, "o", color=c, ms=3.2, mec="white", mew=0.6, label="validation")
        ax[0, j].set_title(f"{arm} (λ={C[arm]['lam']:g})")
        ax[0, j].set_ylabel("flow (x-pred) loss" if arm != "LeWM" else "prediction loss (MSE)")
        ax[1, j].set_ylabel("SIGReg statistic")
        for i in range(2):
            ax[i, j].set_yscale("log")
        ax[1, j].set_xlabel("epoch")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK, lw=1.2), Line2D([], [], color=INK, marker="o", ls="", ms=3.2, mec="white", mew=0.6)]
    fig.legend(h, ["train (EMA α=0.05)", "validation"], loc="outside right center")
    save(fig, f"{out}_train_curves")
    write_csv(f"{out}_train_curves", ["arm", "lambda", "split", "step", "epoch", "pred_loss", "sigreg"], rows)


def epoch_of(stem, spe):  # @E for LeWM (<run>_ep<E>), _step<N> for snapshots, else the run's epoch count
    m_ep, m_st = re.search(r"_ep(\d+)$", stem), re.search(r"_step(\d+)$", stem)
    if m_ep:
        return float(m_ep.group(1))
    if m_st:
        return int(m_st.group(1)) / spe
    a = RUNS / stem / "args.json"
    return float(json.load(open(a))["epochs"]) if a.exists() else np.nan


def load_probes(spe, folder=PROBES):
    """[(arm, epoch, result)] for every probe json in `folder`"""
    out = []
    for f in sorted(glob.glob(str(folder / "*.json"))):
        r = json.load(open(f))
        r["_stem"] = Path(f).stem
        out.append((r["arm"], epoch_of(Path(f).stem, spe), r))
    return out


def fig_over_training(P, out):
    keys = (("valid", "valid fraction (≤2 units of an exit)"), ("windows_2plus_exits", "windows with ≥2 exits hit"),
            (ES, "energy score / mean copy distance"))
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.4), layout="constrained")
    rows = []
    for arm in ARMS:
        pts = sorted([(ep, r) for a, ep, r in P if a == arm], key=lambda t: t[0])
        if not pts:
            continue
        ep = [e for e, _ in pts]
        for a, (k, lab) in zip(ax, keys):
            a.plot(ep, [bget(r, MODE)[k] for _, r in pts], "o-", color=COL[arm], ms=3.5, mec="white",
                   mew=0.6, lw=1.2, label=f"{arm} (λ={pts[0][1]['lambda']:g})")
            a.set_ylabel(lab)
        for e, r in pts:
            b, bm = bget(r, MODE), bget(r, "masked")
            rows.append([arm, r["lambda"], round(e, 3), r["r2_ordinary"], r["r2_landing"], r["err_ordinary"],
                         r["err_landing"], b["valid"], b["coverage_mean"], b["windows_2plus_exits"], b[ES], b["es_ratio"],
                         b["exit_share_tv"]]
                        + list(b["exit_share_of_valid"]) + [bm["valid"], bm["windows_2plus_exits"], bm["es_ratio"],
                                                            bm["exit_share_of_valid"][0],
                                                            bget(r, "unmasked")["valid"], r["checkpoint"]])
    for a in ax:
        a.set_xlabel("epoch")
    ax[0].set_ylim(-0.03, 1.03)
    ax[1].set_ylim(-0.03, 1.03)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside right center")
    save(fig, f"{out}_over_training")
    write_csv(f"{out}_over_training", ["arm", "lambda", "epoch", "r2_ordinary", "r2_landing", "err_ordinary",
                                       "err_landing", f"valid_{MODE}", f"coverage_{MODE}", f"windows_2plus_{MODE}",
                                       f"es_over_mean_copy_{MODE}", f"es_ratio_{MODE}", f"exit_share_tv_{MODE}"] +
              [f"share_{MODE} {e}" for e in EXITS] +
              ["valid_masked", "windows_2plus_masked", "es_masked", "share_masked (1,7)", "valid_unmasked",
               "checkpoint"], rows)


def final_table(P, out):
    """The last checkpoint of each arm: probes, branching (MODE primary; masked, unmasked), share of valid samples per exit."""
    last = {}
    for arm, ep, r in P:
        if arm not in last or ep > last[arm][0]:
            last[arm] = (ep, r)
    head = ["arm", "lambda", "epoch", "R2 ord", "R2 land", "err ord", "err land", "valid", "exits/window",
            "windows >=2 exits", "ES/mean copy", "ES/copy (per window)", "exit-share TV"] + [f"share {e}" for e in EXITS] + \
           ["valid (masked)", "windows >=2 exits (masked)", "ES/copy (masked)", "share (1,7) (masked)",
            "valid (unmasked)", "ES/copy (unmasked)"]
    rows = []
    for arm in ARMS:
        if arm not in last:
            continue
        ep, r = last[arm]
        b, bm, bu = bget(r, MODE), bget(r, "masked"), bget(r, "unmasked")
        rows.append([arm, r["lambda"], ep, r["r2_ordinary"], r["r2_landing"], r["err_ordinary"], r["err_landing"],
                     b["valid"], b["coverage_mean"], b["windows_2plus_exits"], b[ES], b["es_ratio"], b["exit_share_tv"]]
                    + list(b["exit_share_of_valid"]) + [bm["valid"], bm["windows_2plus_exits"], bm["es_ratio"],
                                                        bm["exit_share_of_valid"][0], bu["valid"], bu["es_ratio"]])
    write_csv(f"{out}_table", head, rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    true = next(iter(last.values()))[1].get("true_exit_counts") if last else None
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
         ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    if true:
        md.append(f"\nTrue exits of the {sum(true)} VAL jump windows: " +
                  ", ".join(f"{e} {n}" for e, n in zip(EXITS, true)) + ". Errors in maze units (cell = 4). "
                  + (f"Branching protocol: {MODE} (decision-rate data: one held action per block, chosen before the "
                     "jump). " if AR else f"Branching protocol: {MODE} (post-jump actions of the conditioning block "
                     "drawn from other jump windows); masked = those actions set to 0. ")
                  + "ES/mean copy = mean energy score / mean copy distance (proper); ES/copy (per window) is improper.")
    (TAB / f"{out}_table.md").write_text("\n".join(md) + "\n")
    return last


def fig_summary(last, out):
    """Final checkpoints side by side: valid fraction, windows with >=2 exits, energy score ratio."""
    arms = [a for a in ARMS if a in last]
    if not arms:
        return
    keys = (("valid", "valid fraction"), ("windows_2plus_exits", "windows with ≥2 exits hit"),
            (ES, "energy score / mean copy"))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), layout="constrained")
    x = np.arange(len(arms))
    labels = [f"{arm}\nλ={last[arm][1]['lambda']:g}" for arm in arms]
    for a, (k, lab) in zip(ax, keys):
        v = [bget(last[arm][1], MODE)[k] for arm in arms]
        a.bar(x, v, width=0.6, color=[COL[arm] for arm in arms], edgecolor="white", linewidth=1.0)
        for xi, vi in zip(x, v):
            a.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        a.set_xticks(x)
        a.set_xticklabels(labels)
        a.set_title(lab)
        a.grid(axis="x", visible=False)
        a.margins(y=0.15)
    save(fig, f"{out}_summary")


def fig_lambdas(P, lams):
    """Branching over training for every flow lambda: rows = arm, columns = metric, LeWM as the reference."""
    keys = (("valid", "valid fraction"), ("windows_2plus_exits", "windows with ≥2 exits hit"),
            (ES, "energy score / mean copy"))
    flows = [a for a in FLOWS if any(x == a for x, _, _ in P)]
    if not flows or not lams:
        return
    lew = sorted([(e, r) for a, e, r in P if a == "LeWM"], key=lambda t: t[0])
    fig, axs = plt.subplots(len(flows), 3, figsize=(7.2, 1.9 * len(flows)), squeeze=False)
    rows = []
    for arm, ax_row in zip(flows, axs):
        for lam, c in zip(lams, shades(arm, len(lams))):
            pts = sorted([(e, r) for a, e, r in P if a == arm and same(r["lambda"], lam)], key=lambda t: t[0])
            if not pts:
                continue
            for ax, (k, _) in zip(ax_row, keys):
                ax.plot([e for e, _ in pts], [bget(r, MODE)[k] for _, r in pts], color=c, marker="o",
                        markersize=3, label=f"{arm}, λ = {lam:g}")
            for e, r in pts:
                b, bm, bu = bget(r, MODE), bget(r, "masked"), bget(r, "unmasked")
                rows.append([arm, lam, round(e, 3), b["valid"], b["coverage_mean"], b["windows_2plus_exits"],
                             b[ES], b["es_ratio"], b["exit_share_tv"]] + list(b["exit_share_of_valid"]) +
                            [bm["valid"], bm["windows_2plus_exits"], bm["es_ratio"]] + list(bm["exit_share_of_valid"]) +
                            [bu["valid"], bu["windows_2plus_exits"], r["r2_landing"], r["err_landing"], r["checkpoint"]])
        if lew:
            for ax, (k, _) in zip(ax_row, keys):
                ax.plot([e for e, _ in lew], [bget(r, MODE)[k] for _, r in lew], color=COL["LeWM"],
                        ls="--", marker="s", markersize=3, label=f"LeWM, λ = {lew[0][1]['lambda']:g}")
        for ax, (_, t) in zip(ax_row, keys):
            ax.set_title(t)
            ax.set_xlabel("epoch")
            ax.set_xticks([2, 4, 6, 8, 10])
        ax_row[0].set_ylim(-0.03, 1.03)
        ax_row[1].set_ylim(-0.03, 1.03)
        h, lab = ax_row[0].get_legend_handles_labels()
        ax_row[-1].legend(h, lab, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    save(fig, f"{PFX}_lambdas_over_training")
    write_csv(f"{PFX}_lambdas_over_training",
              ["arm", "lambda", "epoch", f"valid_{MODE}", f"coverage_{MODE}", f"windows_2plus_{MODE}",
               f"es_over_mean_copy_{MODE}", f"es_ratio_{MODE}", f"exit_share_tv_{MODE}"] +
              [f"share_{MODE} {e}" for e in EXITS] +
              ["valid_masked", "windows_2plus_masked", "es_masked"] + [f"share_masked {e}" for e in EXITS] +
              ["valid_unmasked", "windows_2plus_unmasked", "r2_landing", "err_landing", "checkpoint"], rows)


def trainwin(spe):
    """The same checkpoints on VAL jump windows and on TRAIN jump windows they trained on: whether the loss of
    branching with training is over-fitting (branching on TRAIN only) or a loss of modes (neither)."""
    T = load_probes(spe, TRAINWIN)
    if not T:
        print("no train-window results in", TRAINWIN)
        return
    rows, pts = [], []
    order = {a: i for i, a in enumerate(ARMS)}
    for arm, ep, t in sorted(T, key=lambda q: (order[q[0]], q[2]["lambda"], q[1])):
        vf = PROBES / f"{t['_stem']}.json"
        v = json.load(open(vf)) if vf.exists() else None
        for src, r in (("VAL", v), ("TRAIN", t)):
            if r is None:
                continue
            for mode in (MODE, "masked", "unmasked"):
                if mode not in r["branching"]:
                    continue
                b = r["branching"][mode]
                tc = r.get("true_exit_counts", [np.nan] * 3)
                rows.append([t["_stem"], arm, r["lambda"], round(ep, 3), src, mode, b["windows"], b["valid"],
                             b["coverage_mean"], b["windows_2plus_exits"], b["es_ratio"], b.get(ES)] +
                            list(b["exit_share_of_valid"]) + [n / sum(tc) for n in tc])
        pts.append((arm, ep, t, v))
    head = ["model", "arm", "lambda", "epoch", "windows_from", "mode", "n_windows", "valid", "coverage",
            "windows_2plus", "es_ratio", "es_over_mean_copy"] + [f"share {e}" for e in EXITS] + \
           [f"true share {e}" for e in EXITS]
    write_csv(f"{PFX}_trainwin", head, rows)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
         ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    (TAB / f"{PFX}_trainwin.md").write_text("\n".join(md) + "\n")

    # figure (MODE, the primary protocol): VAL filled, TRAIN hollow, one column per checkpoint
    keys = (("valid", "valid fraction"), ("windows_2plus_exits", "windows with ≥2 exits hit"),
            ("share17", "share of valid samples on (1,7)"))
    lams = flow_lams()
    colour = {}
    for arm in FLOWS:
        for lam, c in zip(lams, shades(arm, len(lams))):
            colour[(arm, lam)] = c
    fig, ax = plt.subplots(3, 1, figsize=(max(5.5, 0.75 * len(pts) + 1.8), 5.4), sharex=True)
    x = np.arange(len(pts))

    def val_of(r, k):  # None: a share of (almost) no valid samples is not a share (LeWM: 0-1 valid of 256-1024)
        b = r["branching"].get(MODE)
        if b is None:
            return None
        if k == "share17":
            return b["exit_share_of_valid"][0] if b["valid"] >= 0.02 else None
        return b[k]

    for i, (arm, ep, t, v) in enumerate(pts):
        c = COL["LeWM"] if arm == "LeWM" else colour.get((arm, t["lambda"]), COL[arm])
        for a, (k, _) in zip(ax, keys):
            if v is not None and val_of(v, k) is not None:
                a.plot(i - 0.12, val_of(v, k), "o", color=c, ms=5, mec="white", mew=0.6)
            if val_of(t, k) is not None:
                a.plot(i + 0.12, val_of(t, k), "o", mfc="white", mec=c, mew=1.3, ms=5)
    tv = [q[3]["true_exit_counts"] for q in pts if q[3] is not None]
    tt = [q[2]["true_exit_counts"] for q in pts]
    truth = []
    if tv:
        truth.append(f"VAL {tv[0][0] / sum(tv[0]):.2f}")
    if tt:
        truth.append(f"TRAIN {tt[0][0] / sum(tt[0]):.2f}")
    if truth:
        ax[2].axhline((tv or tt)[0][0] / sum((tv or tt)[0]), color=MUTED, ls="--", lw=1.0)
    short = {"LeWM": "LeWM", "seq-flow": "seq-flow", "DF seq-flow": "DF"}
    for a, (_, t) in zip(ax, keys):
        a.set_title(t)
        a.set_ylim(-0.03, 1.03)
        a.grid(axis="x", visible=False)
    ax[-1].set_xticks(x)
    ax[-1].set_xticklabels([f"{short[arm]}\nλ {r['lambda']:g}\nep {ep:g}" for arm, ep, r, _ in pts], fontsize=6.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK, marker="o", ls="", ms=5, mec="white", mew=0.6),
         Line2D([], [], color=INK, marker="o", ls="", ms=5, mfc="white", mew=1.3)]
    lab = ["VAL windows", "TRAIN windows (trained on)"]
    if truth:
        h.append(Line2D([], [], color=MUTED, ls="--", lw=1.0))
        lab.append("true share of (1,7)\n(" + ", ".join(truth) + ")")
    ax[-1].legend(h, lab, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    save(fig, f"{PFX}_trainwin")


if __name__ == "__main__":
    spe = steps_per_epoch()
    P = load_probes(spe)
    n0 = len(P)
    P = [(a, e, r) for a, e, r in P if MODE in r.get("branching", {})]
    if len(P) < n0:
        print(f"{n0 - len(P)} probe results have no '{MODE}' branching (older evaluation) and are left out")
    lams = flow_lams()
    print("flow lambdas with finished final runs:", lams)
    for lam in lams:
        out = f"{PFX}_lam{lam:g}"
        fig_curves(curves(lam), spe, out)
        Pl = [(a, e, r) for a, e, r in P if a == "LeWM" or same(r["lambda"], lam)]
        if not Pl:
            print("no probe results for lambda", lam, "in", PROBES)
            continue
        fig_over_training(Pl, out)
        last = final_table(Pl, out)
        fig_summary(last, out)
        for arm, (ep, r) in last.items():
            b = bget(r, MODE)
            print(f"λ {lam:g} | {arm:12s} (λ {r['lambda']:g}) ep {ep:g} [{MODE}]: R2 land {r['r2_landing']:.4f} | "
                  f"valid {b['valid']:.3f} 2+ {b['windows_2plus_exits']:.2f} ES/meancopy {b[ES]:.3f} "
                  f"(ES/copy {b['es_ratio']:.3f}) TV {b['exit_share_tv']:.3f} | "
                  f"share (1,7) {b['exit_share_of_valid'][0]:.2f}")
    if P:
        fig_lambdas(P, lams)
    trainwin(spe)
    print("figures ->", FIG, "| tables ->", TAB)
