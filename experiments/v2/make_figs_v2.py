"""Paper figures and tables for the v2 Push-T runs, drawn only from saved run files (no training, no GPU).

usage: make_figs_v2.py screen   lambda screen: v2/runs/S_seqflow_lam*/{log.jsonl,result.json} and
                                v2/probes/pusht_screen/*.json (RBF probes incl. the official LeWM)
       make_figs_v2.py final    10-epoch runs: v2/runs/P_seqflow_lam*/ and P_dfseqflow_lam*/
                                {log.jsonl (train + val loss), eval.jsonl, result.json} (newest finished run per arm)
       make_figs_v2.py final_lams   the same per lambda (pusht_final_lam<L>_*), the lambdas side by side over training,
                                and the RBF probes of the finals vs the official LeWM (v2/probes/pusht_final/*.json)
Writes paper/figs/v2/<name>.pdf + .png and v2/paper_data/<name>.csv + .md. Curves are an exponential moving average
of the values logged every 100 steps (alpha 0.05, stated in the captions); validation points are plotted raw.
Colours: the paper's (main.tex): LeWM #2A78D6, seq-flow #EB6834, seq-flow + DF #1BAF7A; lambda is a magnitude, so
the screen uses one sequential hue (light -> dark orange)."""
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS, PROBES = ROOT / "v2/runs", ROOT / "v2/probes/pusht_screen"
FIG, DATA = ROOT / "paper/figs/v2", ROOT / "v2/paper_data"
C_LEWM, C_FLOW, C_DF = "#2A78D6", "#EB6834", "#1BAF7A"
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})


def ramp(n):
    cmap = mcolors.LinearSegmentedColormap.from_list("flow", ["#F5BFA6", C_FLOW, "#6E2607"])
    return [cmap(x) for x in (np.linspace(0.0, 1.0, n) if n > 1 else [0.5])]


def jl(path):
    path = Path(path)
    return [json.loads(line) for line in open(path)] if path.exists() else []


def ema(y, a=0.05):
    out, m = [], None
    for v in y:
        m = v if m is None else (1 - a) * m + a * v
        out.append(m)
    return out


def lam_of(name):
    return float(str(name).split("lam")[1].split("_")[0])


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", flush=True)


def write_table(rows, name):
    if not rows:
        return
    DATA.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with open(DATA / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    (DATA / f"{name}.md").write_text("\n".join(md) + "\n")
    print("wrote", DATA / f"{name}.csv", flush=True)


def train_records(run_dir):
    rec = jl(Path(run_dir) / "log.jsonl")
    return [r for r in rec if "loss" in r], [r for r in rec if "val_loss" in r]


CURVES = (("loss", "total loss", True), ("pred", "flow-matching loss", True),
          ("sigreg", "SIGReg statistic", True), ("z_std", "latent std", False))


def screen():
    runs = sorted(glob.glob(str(RUNS / "S_seqflow_lam*")), key=lam_of)
    if not runs:
        print("no screen runs found")
        return
    lams = [lam_of(r) for r in runs]
    cols = ramp(len(runs))

    # 1. training curves per lambda
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for run, lam, c in zip(runs, lams, cols):
        tr, _ = train_records(run)
        if not tr:
            continue
        it = [r["it"] for r in tr]
        for ax, (k, title, logy) in zip(axs, CURVES):
            ax.plot(it, ema([r[k] for r in tr]), color=c, label=f"λ = {lam:g}")
    for ax, (k, title, logy) in zip(axs, CURVES):
        ax.set_title(title)
        ax.set_xlabel("training step")
        if logy:
            ax.set_yscale("log")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "pusht_screen_training_curves")

    # 2. probes vs lambda (seq-flow screen) with the official LeWM as reference
    P = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(PROBES / "*.json"))}
    off = P.get("official")
    sf = [(lam_of(n), r) for n, r in P.items() if n.startswith("S_seqflow_lam")]
    sf.sort(key=lambda t: t[0])
    rows = []
    for run, lam in zip(runs, lams):
        name = Path(run).name
        tr, _ = train_records(run)
        res = json.load(open(Path(run) / "result.json")) if (Path(run) / "result.json").exists() else {}
        pr = P.get(name, {})
        e, ro = pr.get("encoder", {}), pr.get("rollout", {}).get("h5", {})
        rows.append({
            "run": name, "lambda": lam, "steps": tr[-1]["it"] + 1 if tr else 0,
            "train_loss_end": tr[-1]["loss"] if tr else float("nan"), "flow_loss_end": tr[-1]["pred"] if tr else float("nan"),
            "sigreg_end": tr[-1]["sigreg"] if tr else float("nan"), "latent_std_end": tr[-1]["z_std"] if tr else float("nan"),
            "effective_rank": res.get("effrank", float("nan")),
            "linear_probe_agent_R2": res.get("probe", {}).get("agent", float("nan")),
            "linear_probe_block_R2": res.get("probe", {}).get("block", float("nan")),
            "linear_probe_angle_R2": res.get("probe", {}).get("angle", float("nan")),
            "copy_ratio_h1": res.get("rollout", {}).get("h1", {}).get("copy_ratio", float("nan")),
            "copy_ratio_h5": res.get("rollout", {}).get("h5", {}).get("copy_ratio", float("nan")),
            "rbf_score": pr.get("score", float("nan")),
            "rbf_agent_R2": e.get("r2_agent_pos", float("nan")), "rbf_block_R2": e.get("r2_block_pos", float("nan")),
            "rbf_angle_R2": e.get("r2_angle", float("nan")), "rbf_velocity_R2": e.get("r2_agent_vel", float("nan")),
            "agent_err": e.get("agent_err", float("nan")), "block_err": e.get("block_err", float("nan")),
            "angle_err_deg": e.get("angle_err_deg", float("nan")), "angle_within_20": e.get("angle_within_20", float("nan")),
            "h5_block_err": ro.get("block_err", float("nan")), "h5_agent_err": ro.get("agent_err", float("nan")),
            "h5_angle_err_deg": ro.get("angle_err_deg", float("nan"))})
    if off:
        e, ro = off["encoder"], off["rollout"]["h5"]
        rows.append({k: float("nan") for k in rows[0]} | {
            "run": "official LeWM", "lambda": "LeWM", "rbf_score": off["score"],
            "rbf_agent_R2": e["r2_agent_pos"], "rbf_block_R2": e["r2_block_pos"], "rbf_angle_R2": e["r2_angle"],
            "rbf_velocity_R2": e["r2_agent_vel"], "agent_err": e["agent_err"], "block_err": e["block_err"],
            "angle_err_deg": e["angle_err_deg"], "angle_within_20": e["angle_within_20"],
            "h5_block_err": ro["block_err"], "h5_agent_err": ro["agent_err"], "h5_angle_err_deg": ro["angle_err_deg"]})
    write_table(rows, "pusht_screen_table")
    if not sf:
        return

    panels = (("score", "probe score (mean R²)", lambda r: r["score"]),
              ("agent", "agent position R²", lambda r: r["encoder"]["r2_agent_pos"]),
              ("block", "block position R²", lambda r: r["encoder"]["r2_block_pos"]),
              ("angle", "block angle R²", lambda r: r["encoder"]["r2_angle"]),
              ("h5", "block error, 5-step rollout", lambda r: r["rollout"]["h5"]["block_err"]))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.8))
    axs = axs.ravel()
    x = [t[0] for t in sf]
    pos = list(range(len(x)))  # lambda grid on evenly spaced positions (labels give the values)
    for ax, (_, title, f) in zip(axs, panels):
        ax.plot(pos, [f(r) for _, r in sf], color=C_FLOW, marker="o", markersize=4, label="seq-flow (2-epoch screen)")
        if off:
            ax.axhline(f(off), color=C_LEWM, linestyle="--", linewidth=1.2, label="LeWM (official checkpoint)")
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_xlabel("λ")
        ax.set_title(title)
        ax.margins(y=0.15)
    h, l = axs[0].get_legend_handles_labels()
    axs[5].axis("off")
    axs[5].legend(h, l, loc="center")
    fig.tight_layout()
    save(fig, "pusht_screen_probes_vs_lambda")

    # 3. rollout probe errors over the horizon, every lambda vs the official LeWM
    hs = [1, 2, 3, 4, 5]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.9))
    for (lam, r), c in zip(sf, ramp(len(sf))):
        for ax, k in zip(axs, ("block_err", "agent_err", "angle_err_deg")):
            ax.plot(hs, [r["rollout"][f"h{h}"][k] for h in hs], color=c, marker="o", markersize=3, label=f"λ = {lam:g}")
    if off:
        for ax, k in zip(axs, ("block_err", "agent_err", "angle_err_deg")):
            ax.plot(hs, [off["rollout"][f"h{h}"][k] for h in hs], color=C_LEWM, linestyle="--", marker="s",
                    markersize=3, label="LeWM (official)")
    for ax, t in zip(axs, ("block position error", "agent position error", "block angle error (deg)")):
        ax.set_title(t)
        ax.set_xlabel("prediction horizon (model steps)")
        ax.set_xticks(hs)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "pusht_screen_rollout_probe_errors")


def finished(prefix, lam=None):
    """finished runs only (result.json is written at the end): cancelled stubs never enter a figure"""
    done = [d for d in glob.glob(str(RUNS / f"{prefix}*")) if (Path(d) / "result.json").exists()]
    return [d for d in done if lam is None or abs(lam_of(Path(d).name) - lam) < 1e-9]


def final(lam=None, out="pusht_final"):
    # lam None: the newest finished run per arm (the lambda 0.04 figures); else that lambda's runs
    runs = (("P_seqflow_lam", C_FLOW, "seq-flow", "-", "o"), ("P_dfseqflow_lam", C_DF, "seq-flow + DF", "--", "^"))
    found = []
    for n, c, lab, ls, mk in runs:
        done = finished(n, lam)
        if done:
            found.append((max(done, key=lambda d: (Path(d) / "result.json").stat().st_mtime), c, lab, ls, mk))
    if not found:
        print("no finished final runs found")
        return
    for run, *_ in found:
        print("final run:", run, flush=True)
    a0 = json.load(open(Path(found[0][0]) / "args.json"))
    spe = a0["steps"] / a0["epochs"] if a0.get("epochs") else 1.0  # steps per epoch (x-axis in epochs)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for run, c, lab, ls, mk in found:
        tr, va = train_records(run)
        for ax, (k, title, logy) in zip(axs, CURVES):
            if tr:
                ax.plot([r["it"] / spe for r in tr], ema([r[k] for r in tr]), color=c, linestyle=ls,
                        label=f"{lab} (train)")
            vk = {"loss": "val_loss", "pred": "val_pred", "sigreg": "val_sigreg"}.get(k)
            if vk and va:
                ax.plot([r["it"] / spe for r in va], [r[vk] for r in va], color=c, linestyle="none", marker=mk,
                        markersize=2.5, alpha=0.8, label=f"{lab} (validation)")
    for ax, (k, title, logy) in zip(axs, CURVES):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        if logy:
            ax.set_yscale("log")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, f"{out}_training_curves")

    rows = []
    for run, c, lab, ls, mk in found:
        ev = jl(Path(run) / "eval.jsonl")
        res = json.load(open(Path(run) / "result.json")) if (Path(run) / "result.json").exists() else None
        pts = ev + ([{"it": json.load(open(Path(run) / "args.json"))["steps"], **res}] if res else [])
        for p in pts:
            rows.append({"run": Path(run).name, "step": p["it"], "epoch": round(p["it"] / spe, 2),
                         "effective_rank": p.get("effrank", float("nan")),
                         "probe_agent_R2": p["probe"].get("agent", float("nan")),
                         "probe_block_R2": p["probe"].get("block", float("nan")),
                         "probe_angle_R2": p["probe"].get("angle", float("nan")),
                         "copy_ratio_h1": p["rollout"]["h1"]["copy_ratio"],
                         "copy_ratio_h5": p["rollout"].get("h5", {}).get("copy_ratio", float("nan")),
                         "energy_score_ratio": p.get("es_ratio", float("nan"))})
    write_table(rows, f"{out}_eval_over_training")
    if rows:
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.9))
        for run, c, lab, ls, mk in found:
            rr = [r for r in rows if r["run"] == Path(run).name]
            st = [r["epoch"] for r in rr]
            for ax, k in zip(axs, ("probe_block_R2", "probe_angle_R2", "copy_ratio_h5")):
                ax.plot(st, [r[k] for r in rr], color=c, linestyle=ls, marker=mk, markersize=3, label=lab)
        for ax, t in zip(axs, ("block position R² (linear probe)", "block angle R² (linear probe)",
                               "5-step rollout error / copy")):
            ax.set_title(t)
            ax.set_xlabel("epoch")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        save(fig, f"{out}_eval_over_training")


def final_lams():
    """every lambda with finished final runs: its own figures/tables (pusht_final_lam<L>_*), then the lambdas side by
    side over training (in-training linear probes) and the RBF probes of the finals (v2/probes/pusht_final/, the
    screen's selection criterion) next to the official LeWM"""
    arms = (("P_seqflow_lam", "seq-flow", C_FLOW, "#F5BFA6", "#6E2607"),
            ("P_dfseqflow_lam", "seq-flow + DF", C_DF, "#A8E3CB", "#0B4D35"))
    lams = sorted({lam_of(Path(d).name) for n, *_ in arms for d in finished(n)})
    print("lambdas with finished final runs:", lams, flush=True)
    for lam in lams:
        final(lam, f"pusht_final_lam{lam:g}")
    if not lams:
        return

    def shades(lo, hi):  # lambda is a magnitude: one hue per arm, light (small lambda) -> dark (large lambda)
        cmap = mcolors.LinearSegmentedColormap.from_list("arm", [lo, hi])
        return [cmap(x) for x in (np.linspace(0.25, 1.0, len(lams)) if len(lams) > 1 else [0.6])]

    # lambdas over training: rows = arm, columns = metric
    mets = (("probe_block_R2", "block position R² (linear probe)"), ("probe_angle_R2", "block angle R² (linear probe)"),
            ("copy_ratio_h5", "5-step rollout error / copy"))
    fig, axs = plt.subplots(len(arms), 3, figsize=(7.2, 1.9 * len(arms)), squeeze=False)
    rows = []
    for (n, lab, _, lo, hi), ax_row in zip(arms, axs):
        for lam, c in zip(lams, shades(lo, hi)):
            done = finished(n, lam)
            if not done:
                continue
            run = Path(max(done, key=lambda d: (Path(d) / "result.json").stat().st_mtime))
            a = json.load(open(run / "args.json"))
            spe = a["steps"] / a["epochs"] if a.get("epochs") else 1.0
            res = json.load(open(run / "result.json"))
            pts = jl(run / "eval.jsonl") + [{"it": a["steps"], **res}]
            rr = [{"run": run.name, "arm": lab, "lambda": lam, "step": q["it"], "epoch": round(q["it"] / spe, 2),
                   "probe_agent_R2": q["probe"].get("agent", float("nan")),
                   "probe_block_R2": q["probe"].get("block", float("nan")),
                   "probe_angle_R2": q["probe"].get("angle", float("nan")),
                   "copy_ratio_h5": q["rollout"].get("h5", {}).get("copy_ratio", float("nan")),
                   "energy_score_ratio": q.get("es_ratio", float("nan"))} for q in pts]
            rows += rr
            for ax, (k, _) in zip(ax_row, mets):
                ax.plot([r["epoch"] for r in rr], [r[k] for r in rr], color=c, marker="o", markersize=3,
                        label=f"{lab}, λ = {lam:g}")
        for ax, (_, t) in zip(ax_row, mets):
            ax.set_title(t)
            ax.set_xlabel("epoch")
        h, l = ax_row[0].get_legend_handles_labels()
        ax_row[-1].legend(h, l, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    save(fig, "pusht_final_lambdas_over_training")
    write_table(rows, "pusht_final_lambdas_over_training")

    # RBF probes of the finals and the official LeWM (written by fmjepa/probe_eval.py in the same job)
    P = {Path(f).stem: json.load(open(f)) for f in glob.glob(str(ROOT / "v2/probes/pusht_final/*.json"))}
    if not P:
        print("no RBF probe results in v2/probes/pusht_final")
        return
    series = [("official", "LeWM (official)", C_LEWM, "--", "s")]
    for n, lab, _, lo, hi in arms:
        for lam, c in zip(lams, shades(lo, hi)):
            if f"{n}{lam:g}" in P:
                series.append((f"{n}{lam:g}", f"{lab}, λ = {lam:g}", c, "-" if "df" not in n else "--",
                               "o" if "df" not in n else "^"))
    trows = []
    for key, lab, *_ in series:
        if key not in P:
            continue
        r = P[key]
        e, ro = r["encoder"], r["rollout"]["h5"]
        trows.append({"model": lab, "rbf_score": r["score"], "rbf_agent_R2": e["r2_agent_pos"],
                      "rbf_block_R2": e["r2_block_pos"], "rbf_angle_R2": e["r2_angle"],
                      "rbf_velocity_R2": e["r2_agent_vel"], "agent_err": e["agent_err"], "block_err": e["block_err"],
                      "angle_err_deg": e["angle_err_deg"], "angle_within_20": e["angle_within_20"],
                      "h5_block_err": ro["block_err"], "h5_agent_err": ro["agent_err"],
                      "h5_angle_err_deg": ro["angle_err_deg"]})
    write_table(trows, "pusht_final_rbf_probes")
    hs = [1, 2, 3, 4, 5]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.9))
    for key, lab, c, ls, mk in series:
        if key not in P:
            continue
        for ax, k in zip(axs, ("block_err", "agent_err", "angle_err_deg")):
            ax.plot(hs, [P[key]["rollout"][f"h{h}"][k] for h in hs], color=c, linestyle=ls, marker=mk, markersize=3,
                    label=lab)
    for ax, t in zip(axs, ("block position error", "agent position error", "block angle error (deg)")):
        ax.set_title(t)
        ax.set_xlabel("prediction horizon (model steps)")
        ax.set_xticks(hs)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "pusht_final_rbf_rollout_errors")


if __name__ == "__main__":
    style()
    {"screen": screen, "final": final, "final_lams": final_lams}[sys.argv[1]]()
