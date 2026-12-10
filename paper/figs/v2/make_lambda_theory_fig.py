"""Figure and table: checks of the SIGReg-weight theory (docs/lambda_theory.md) on Push-T.
(a) SIGReg statistic of Gaussian latents of rank r (trace D): Monte Carlo through the training code's SIGReg vs the
    closed form and its second-order expansion (Proposition 1).
(b) water-filling (Theorem 1): eigenvalue c_k of the latent covariance against the prediction loss per unit variance
    rho_k along e_k, three SIGReg weights; lines: c = (mu - rho) / alpha, alpha = 2 kappa lambda / (D + 2), no fit.
(c) participation ratio of the latents: measured vs predicted from the measured rho spectrum.
(d) water level mu against lambda.
(e) encoder-gradient noise of lambda * SIGReg relative to the prediction-loss gradient, against lambda.
(f) linear-probe R^2 of the state at the end of training, against lambda.
Data: v2/runs/lambda_theory/constants.json, v2/runs/lambda_theory/ckpt/<name>.json (checkpoint measurements),
v2/runs/L_seqflow_lam<lambda>/{theory.jsonl,result.json}, v2/runs/{S,P}_seqflow_lam<lambda>/result.json.
Outputs: paper/figs/v2/lambda_theory.{pdf,png}, v2/paper_data/lambda_theory.{csv,md}.
usage, from the repository root: python paper/figs/v2/make_lambda_theory_fig.py"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
SEQ = "#EB6834"
RAMP = ("#F2A77D", "#EB6834", "#B9471F", "#6E2A12")
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "pdf.fonttype": 42})


def jl(p):
    return [json.loads(x) for x in open(p)] if p.exists() else []


def res_of(name):
    p = REPO / f"v2/runs/{name}/result.json"
    return json.loads(p.read_text()) if p.exists() else None


# seq-flow on Push-T at the end of training: 2 epochs (the screen, S_*) and 10 epochs (finals P_* and R2 runs L_*)
two_epoch, ten_epoch, other = [], [], []  # (name, lambda, theory dict, result dict)
for p in sorted((REPO / "v2/runs/lambda_theory/ckpt").glob("*.json")):
    th = json.loads(p.read_text())
    m = (th["name"], th["lam"], th, res_of(th["name"]))
    if th["name"].startswith("S_seqflow_lam"):
        two_epoch.append(m)
    elif th["name"].startswith("P_seqflow_lam") and "_step" not in th["name"]:
        ten_epoch.append(m)
    else:
        other.append(m)  # DF finals, snapshots over training, teleport
for d in sorted((REPO / "v2/runs").glob("L_seqflow_lam*")):
    a = json.loads((d / "args.json").read_text()) if (d / "args.json").exists() else {}
    if a.get("stop_after") or not (d / "result.json").exists():  # only complete 10-epoch runs (not the 35k-step tests)
        continue
    rows = [r for r in jl(d / "theory.jsonl") if "error" not in r]
    if rows:
        ten_epoch.append((d.name, rows[-1]["lam"], rows[-1], res_of(d.name)))


def nu(th):
    g = th.get("grad", {})
    return th["lam"] * g["sigreg_noise"] / g["pred_rms"] if g.get("pred_rms") else float("nan")


fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.4))
ax = ax.ravel()
# (a) Proposition 1
cpath = REPO / "v2/runs/lambda_theory/constants.json"
if cpath.exists():
    C = json.loads(cpath.read_text())
    rk = C["rank"]
    pr = [x["participation_ratio"] for x in rk]
    ax[0].plot(pr, [x["exact"] for x in rk], color=INK, lw=1.0, label="closed form")
    ax[0].plot(pr, [x["quadratic"] for x in rk], color=MUTED, lw=1.0, ls="--", label="2nd order")
    ax[0].plot(pr, [x["sigreg_mc"] for x in rk], ls="none", marker="o", ms=3, mfc="white", mew=0.8, color=SEQ,
               label="SIGReg (Monte Carlo)")
    ax[0].axhline(C["floor"], color=MUTED, lw=0.7, ls=":")
    ax[0].set(xscale="log", yscale="log", xlabel="rank of the latents (participation ratio)",
              ylabel="SIGReg statistic (↓)", title="(a) SIGReg of rank-$r$ Gaussian latents")
    ax[0].legend(loc="upper right")
# (b) water-filling scatter, three weights at 10 epochs
pick = []
for lam_t in (0.04, 0.11, 2.0):
    cands = [m for m in ten_epoch if abs(m[1] - lam_t) < 1e-9]
    if cands:
        pick.append(cands[-1])
for k, (name, lam, th, _) in enumerate(pick):
    c, rho = np.array(th["c"]), np.array(th["rho_mean"])
    col = RAMP[[0, 1, 3][k]]
    m = c > 1e-3 * c.mean()
    ax[1].plot(rho[m], c[m], ls="none", marker="o", ms=2, alpha=0.7, color=col, label=f"$\\lambda$ = {lam:g}")
    rr = np.linspace(0, 0.98 * max(th["mu_k_median"], 1e-3), 50)
    ax[1].plot(rr, (th["mu_k_median"] - rr) / th["alpha"], color=col, lw=0.9)
ax[1].set(xlabel="loss per unit variance $\\rho_k$", ylabel="variance $c_k$", yscale="log",
          title="(b) eigenvalue vs $\\rho_k$ (lines: theory)")
if pick:
    ax[1].legend(loc="upper right")
# (c) predicted vs measured rank
for name, lam, th, _ in two_epoch + ten_epoch + other:
    mk = "s" if name.startswith(("L_", "P_")) else ("D" if name.startswith(("TA5", "TF")) else "o")
    ax[2].plot(th["participation_ratio"], th["pr_pred"], ls="none", marker=mk, ms=3.2, mfc="white", mew=0.8, color=SEQ)
lim = [1, 200]
ax[2].plot(lim, lim, color=MUTED, lw=0.7, ls=":")
ax[2].set(xscale="log", yscale="log", xlabel="measured participation ratio", ylabel="predicted (from $\\rho_k$)",
          title="(c) rank: theory vs measured")
# (d)-(f) against lambda: 2 epochs (light) and 10 epochs (dark)
SER = ((sorted(two_epoch, key=lambda m: m[1]), RAMP[0], "2 epochs"), (sorted(ten_epoch, key=lambda m: m[1]), RAMP[3], "10 epochs"))
for te, col, lab in SER:
    if not te:
        continue
    lams = [m[1] for m in te]
    ax[3].plot(lams, [m[2]["mu_k_median"] for m in te], marker="o", ms=3, color=col, label=f"{lab}, measured")
    ax[3].plot(lams, [m[2]["mu_pred"] for m in te], marker="s", ms=3, mfc="white", color=col, lw=0.8, ls="--",
               label=f"{lab}, from $\\rho_k$")
    ax[4].plot(lams, [nu(m[2]) for m in te], marker="o", ms=3, color=col, label=lab)
    for key, ls in (("agent", "-"), ("block", "--"), ("angle", ":")):
        pts = [(m[1], m[3]["probe"][key]) for m in te if m[3] is not None]
        ax[5].plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker="o", ms=2.6, color=col,
                   label=f"{key}, {lab}")
ax[3].axhline(1.0, color=MUTED, lw=0.7, ls=":")
ax[3].set(xscale="log", yscale="log", xlabel="SIGReg weight $\\lambda$", ylabel="water level $\\mu$",
          title="(d) water level")
ax[3].legend(loc="upper left", fontsize=5.5)
ax[4].axhline(1.0, color=MUTED, lw=0.7, ls=":")
ax[4].set(xscale="log", yscale="log", xlabel="SIGReg weight $\\lambda$",
          ylabel="$\\lambda$ SIGReg-gradient noise / pred. gradient", title="(e) gradient noise ratio $\\nu$")
ax[4].legend(loc="upper left")
ax[5].set(xscale="log", xlabel="SIGReg weight $\\lambda$", ylabel="probe $R^2$ (↑)", title="(f) state in the latents",
          ylim=(0, 1))
ax[5].legend(loc="lower right", fontsize=5.5, ncol=2)
fig.tight_layout(w_pad=1.2, h_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(REPO / f"paper/figs/v2/lambda_theory.{ext}", dpi=200)
print("wrote paper/figs/v2/lambda_theory.{pdf,png}")

# paper version: the parts that hold at 10 epochs, nothing the R2 / R3 figure already shows
# (a) SIGReg's closed form, (b) water level against lambda (measured and from rho_k), (c) gradient noise ratio nu
te = sorted(ten_epoch, key=lambda m: m[1])
fig2, bx = plt.subplots(1, 3, figsize=(7.0, 2.0))
if cpath.exists():
    bx[0].plot(pr, [x["exact"] for x in rk], color=INK, lw=1.0, label="closed form")
    bx[0].plot(pr, [x["quadratic"] for x in rk], color=MUTED, lw=1.0, ls="--", label="2nd order")
    bx[0].plot(pr, [x["sigreg_mc"] for x in rk], ls="none", marker="o", ms=3, mfc="white", mew=0.8, color=SEQ,
               label="Monte Carlo")
    bx[0].axhline(C["floor"], color=MUTED, lw=0.7, ls=":")
    bx[0].set(xscale="log", yscale="log", xlabel="rank of the latents", ylabel="SIGReg statistic",
              title="(a) SIGReg of rank-$r$ Gaussian latents")
    bx[0].legend(loc="upper right")
if te:
    lams = [m[1] for m in te]
    bx[1].plot(lams, [m[2]["mu_k_median"] for m in te], marker="o", ms=3, color=RAMP[3], label="measured")
    bx[1].plot(lams, [m[2]["mu_pred"] for m in te], marker="s", ms=3, mfc="white", color=RAMP[3], lw=0.8, ls="--",
               label="from $\\rho_k$")
    bx[2].plot(lams, [nu(m[2]) for m in te], marker="o", ms=3, color=RAMP[3])
bx[1].axhline(1.0, color=MUTED, lw=0.7, ls=":")
bx[1].set(xscale="log", yscale="log", xlabel="SIGReg weight $\\lambda$", ylabel="water level $\\mu$",
          title="(b) least predictable direction kept")
bx[1].legend(loc="upper left")
bx[2].axhline(1.0, color=MUTED, lw=0.7, ls=":")
bx[2].set(xscale="log", yscale="log", xlabel="SIGReg weight $\\lambda$", ylabel="$\\nu$",
          title="(c) SIGReg-gradient noise / prediction gradient")
fig2.tight_layout(w_pad=1.2)
for ext in ("pdf", "png"):
    fig2.savefig(REPO / f"paper/figs/v2/lambda_theory_paper.{ext}", dpi=200)
print("wrote paper/figs/v2/lambda_theory_paper.{pdf,png}")

rows = []
for name, lam, th, res in two_epoch + ten_epoch + other:
    g = th.get("grad", {})
    sg = th["sigreg_gauss_formula"]
    rows.append({"model": name, "lambda": lam, "PR": round(th["participation_ratio"], 1),
                 "PR_pred": round(th["pr_pred"], 1), "n_active": th["n_active"], "n_active_pred": th["n_active_pred"],
                 "mu_median": round(th["mu_k_median"], 4), "mu_q25": round(th["mu_k_q25"], 4),
                 "mu_q75": round(th["mu_k_q75"], 4), "mu_pred": round(th["mu_pred"], 4),
                 "slope_fit": round(th["slope_fit"], 3), "slope_pred": round(th["slope_pred"], 3),
                 "d_eff": round(th["d_eff"], 2), "lam_wf": round(th["lam_wf"], 4), "lam_wf_loss": round(th["lam_wf_loss"], 4),
                 "pred_loss_per_dim": round(th["pred_loss_per_dim"], 5), "m1": round(th["m1"], 4),
                 "sigreg_real": round(th["sigreg_real"], 3), "sigreg_gauss_C": round(th["sigreg_gauss_same_cov"], 3),
                 "sigreg_gauss_I": round(th["sigreg_gauss_identity"], 3), "sigreg_formula": round(sg["exact"], 3),
                 "sigreg_quad": round(sg["quadratic"], 3),
                 "grad_pred_rms": g.get("pred_rms"), "grad_sigreg_noise": g.get("sigreg_noise"),
                 "grad_sigreg_signal_sq": g.get("sigreg_signal_sq"), "grad_pred_signal_sq": g.get("pred_signal_sq"),
                 "nu": round(nu(th), 4) if g else None, "cos_pred_sigreg": g.get("cos_pred_sigreg")})
if rows:
    keys = list(rows[0])
    dst = REPO / "v2/paper_data/lambda_theory"
    with open(dst.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("" if r[k] is None else (f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]))
                             for k in keys) + " |" for r in rows]
    md += ["", "Theory checks (docs/lambda_theory.md). PR: participation ratio of the latent covariance (all frames); "
           "PR_pred / n_active_pred: water-filling prediction from the measured rho spectrum; mu: rho_k + alpha c_k over "
           "active directions (constant under the theory) and the predicted water level; slope: least-squares slope of "
           "c_k on rho_k vs -1/alpha; lam_wf = (2 + sum_k (1 - rho_k)_+) / (2 kappa); SIGReg: real latents, Gaussian "
           "with the same covariance, Gaussian N(0, I), closed form; nu = lambda x SIGReg-gradient noise / "
           "prediction-gradient RMS (encoder parameters)."]
    dst.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
