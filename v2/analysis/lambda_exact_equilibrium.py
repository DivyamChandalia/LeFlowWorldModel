"""Water-filling with the EXACT Gaussian SIGReg objective instead of its second-order expansion (docs/lambda_theory.md;
review 2026-12-10: "solve the exact Gaussian equilibrium numerically ... check whether the 5-10x slope discrepancy
remains").

For each measured checkpoint (v2/runs/lambda_theory/ckpt/<name>.json: eigenvalues c_k, loss per unit variance rho_k):
    minimise  J(c) = (1/D) sum_k rho_k c_k + lambda E_u[ psi(v_u) + f(v_u) ],   v_u = sum_k c_k u_k^2,  c >= 0,
    psi(v) = B sum_j W_j (exp(-v t_j^2/2) - exp(-t_j^2/2))^2,   f(v) = sum_j W_j (1 - exp(-v t_j^2))
(exact expectation of the training code's SIGReg for Gaussian latents; E_u over N fixed random unit vectors), by
L-BFGS-B from two starts (isotropic and the measured spectrum), keeping the lower objective. The same solver on the
second-order objective must reproduce the closed-form water-filling (a check of the solver). Compares, per model: the
participation ratio and the slope of c_k on rho_k (kept directions) measured / closed form / exact.
Outputs: v2/paper_data/lambda_exact_equilibrium.{csv,md}.
usage, from the repository root: python v2/analysis/lambda_exact_equilibrium.py"""
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[2]
K = 17
t = np.linspace(0, 3, K)
dt = 3 / (K - 1)
W = np.full(K, 2 * dt)
W[[0, -1]] = dt
W = W * np.exp(-t ** 2 / 2)  # the training code's trapezoid weights times the window
PHI = np.exp(-t ** 2 / 2)


def sigreg_exact(v, B):
    """psi + f and its derivative in v (arrays over projections)."""
    e = np.exp(-np.outer(v, t ** 2) / 2)  # (N, K)
    diff = e - PHI
    psi = B * (diff ** 2) @ W
    dpsi = B * (2 * diff * (-t ** 2 / 2) * e) @ W
    e2 = e ** 2
    f = (1 - e2) @ W
    df = (t ** 2 * e2) @ W
    return psi + f, dpsi + df


def solve(rho, lam, B, U2, c0s, quadratic=False, kappa=None, floor=None):
    D = len(rho)

    def J(c):
        v = U2 @ c
        if quadratic:  # S ~ floor + kappa/2 E_u (v - 1)^2  (the expansion used in Theorem 1)
            s, ds = floor + kappa / 2 * (v - 1) ** 2, kappa * (v - 1)
        else:
            s, ds = sigreg_exact(v, B)
        val = rho @ c / D + lam * s.mean()
        grad = rho / D + lam * (U2.T @ ds) / len(v)
        return val, grad

    best = None
    for c0 in c0s:
        r = minimize(J, c0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * D,
                     options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-14, "gtol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun, best.success


def pr(c):
    return float(c.sum() ** 2 / max((c ** 2).sum(), 1e-300))


def slope(rho, c):
    m = c > 1e-3 * c.mean()
    return float(np.polyfit(rho[m], c[m], 1)[0]) if m.sum() >= 3 else float("nan"), int(m.sum())


rng = np.random.default_rng(0)
rows = []
for p in sorted(glob.glob(str(REPO / "v2/runs/lambda_theory/ckpt/*.json"))):
    th = json.loads(Path(p).read_text())
    B, D, lam, kappa, floor = th["B"], th["D"], th["lam"], th["kappa"], th["sigreg_floor"]
    c_meas = np.array(th["c"])
    U = rng.standard_normal((4096, D))
    U2 = (U / np.linalg.norm(U, axis=1, keepdims=True)) ** 2
    starts = [np.ones(D), c_meas * D / max(c_meas.sum(), 1e-12)]
    for rho_key in ("rho_mean", "rho_loss"):
        rho = np.clip(np.array(th[rho_key]), 0, 1e3)
        alpha = 2 * kappa * lam / (D + 2)
        # closed-form water-filling (Theorem 1)
        lo, hi = 0.0, kappa * lam
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.clip(mid - rho, 0, None).sum() + 2 * mid < 2 * kappa * lam else (lo, mid)
        c_wf = np.clip((lo + hi) / 2 - rho, 0, None) / alpha
        c_q, _, ok_q = solve(rho, lam, B, U2, starts, quadratic=True, kappa=kappa, floor=floor)
        c_x, jx, ok_x = solve(rho, lam, B, U2, starts)
        s_m, n_m = slope(rho, c_meas)
        s_q, n_q = slope(rho, c_q)
        s_x, n_x = slope(rho, c_x)
        rows.append({"model": th["name"], "lambda": lam, "rho": rho_key,
                     "PR_measured": round(pr(c_meas), 1), "PR_closed_form": round(pr(c_wf), 1),
                     "PR_quadratic_solver": round(pr(c_q), 1), "PR_exact": round(pr(c_x), 1),
                     "n_active_measured": n_m, "n_active_quadratic": n_q, "n_active_exact": n_x,
                     "slope_measured": round(s_m, 3), "slope_closed_form": round(-1 / alpha, 3),
                     "slope_quadratic_solver": round(s_q, 3), "slope_exact": round(s_x, 3),
                     "m1_measured": round(float(c_meas.mean()), 4), "m1_exact": round(float(c_x.mean()), 4),
                     "kappa_implied_by_measured_slope": round(-(D + 2) / (2 * lam * s_m), 1) if s_m < 0 else None,
                     "solver_ok": bool(ok_q and ok_x)})
        r = rows[-1]
        print(f"{th['name']:30s} {rho_key:8s} PR meas {r['PR_measured']:6.1f} wf {r['PR_closed_form']:6.1f} "
              f"quad {r['PR_quadratic_solver']:6.1f} exact {r['PR_exact']:6.1f} | slope meas {r['slope_measured']:8.2f} "
              f"wf {r['slope_closed_form']:8.2f} quad {r['slope_quadratic_solver']:8.2f} exact {r['slope_exact']:8.2f} | "
              f"kappa implied {r['kappa_implied_by_measured_slope']} | ok {r['solver_ok']}", flush=True)

keys = list(rows[0])
dst = REPO / "v2/paper_data/lambda_exact_equilibrium"
with open(dst.with_suffix(".csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
md += ["| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |" for r in rows]
md += ["", "Equilibrium spectra from the measured rho spectrum (v2/runs/lambda_theory/ckpt/): closed-form water-filling "
       "(second-order SIGReg), the same objective solved numerically (solver check: must match the closed form), and the "
       "exact Gaussian SIGReg expectation solved numerically (L-BFGS-B, 4,096 fixed projections, best of an isotropic "
       "and the measured start). Slope: least-squares slope of c_k on rho_k over kept directions (c_k > 1e-3 mean). "
       "kappa implied: the curvature for which the closed form's slope -(D+2)/(2 kappa lambda) equals the measured slope "
       "(kappa of the training code's SIGReg at B = 128: 30.87)."]
dst.with_suffix(".md").write_text("\n".join(md) + "\n")
print(f"wrote {dst}.{{csv,md}}")
