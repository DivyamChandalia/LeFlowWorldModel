"""Second-round diagnostics for the SIGReg-weight theory (docs/lambda_theory.md, Section 7; reviews of 2026-12-10).
Per checkpoint, with three disjoint sets of validation windows A, B, C (random order, so every batch of 128 windows is
an i.i.d.-like draw; the first round's batches were consecutive windows):
 1. Reliability of rho_k. Eigenbasis e_k and eigenvalues c_k from set A; rho_k on B and on C along the same fixed e_k
    (residual second moment of the M-sample predictive mean, Monte-Carlo part removed, over the set's own variance).
    Split-half correlation, attenuation factor cov(B, C) / var(B), the OLS slope of c^A on rho^B and the instrumental-
    variable slope cov(c^A, rho^C) / cov(rho^B, rho^C) (consistent under independent measurement error), against the
    water-filling slope -(D + 2) / (2 kappa lambda).
 2. SIGReg's marginal cost per direction, dS/dc_k, by central differences (variance along e_k scaled by 1 +- delta, the
    same projections and batches), on the real latents and on Gaussian latents with the same covariance; the slope of
    dS/dc_k on c_k gives the effective curvature kappa_eff = slope * D (D + 2) / 2 (Gaussian theory: kappa).
 3. SIGReg on the real latents with i.i.d.-like batches, in eval mode and in train mode (the training-time statistic),
    against Gaussian latents with the same covariance and N(0, I).
 4. Adam's view of the encoder gradients: per-coordinate sums over N training batches of g_P (prediction loss) and g_S
    (SIGReg, independent projections per call) give, for any weight lambda', Adam's second moment
    v = E g_P^2 + 2 lambda' E g_P g_S + lambda'^2 E g_S^2 and the signal-to-noise ratio of the prediction signal in the
    preconditioned update, per step and after momentum (beta1 = 0.9 keeps (1 - beta1) / (1 + beta1) of independent
    per-step noise variance), raw and preconditioned. lambda_crit: the weight where the momentum SNR crosses 1.
usage, from the repository root:
  python fmjepa/lambda_diag.py run OUT_DIR [--smoke] NAME [NAME ...]     checkpoints in $FMJEPA_CKPT
  python fmjepa/lambda_diag.py summary OUT_DIR                           -> v2/paper_data/lambda_diag.{csv,md}"""
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from train import FS, to_img  # noqa: E402
from lambda_theory import _ac, _flat, sigreg_consts  # noqa: E402

BETA1 = 0.9
MOM = (1 - BETA1) / (1 + BETA1)
LAM_SWEEP = (0.005, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.25, 0.4, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0)
REPO = ROOT.parent
WORKERS = int(os.environ.get("DIAG_WORKERS", 6))  # loader processes: the HDF5 reads, not the GPU, set the pace otherwise
_DATA = {}  # one data object per (dataset, history): a second h5py open of the same file fails (SWMR flag)


def build(name, dev):
    from lewm_fm import CKPT, LeWMFM, make_data
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
    a = ck["args"]
    if (a["data"], a["H"]) not in _DATA:
        _DATA[(a["data"], a["H"])] = make_data(a["data"], a["H"])
    data = _DATA[(a["data"], a["H"])]
    m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=a["K_pred"], A=getattr(data, "A", 2),
               head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False),
               shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False),
               flow_depth=a.get("flow_depth", 4), img=getattr(data, "img", 112), grad_ckpt=False)
    m.load_state_dict(ck["model"])
    m = m.to(dev)
    m.tau_ctx, m.df_tau_min = a.get("tau_ctx", 1.0), a.get("df_tau_min", 0.0)
    m.history_mask_prob = a.get("history_mask_prob", 0.0)
    m.enc_fm_w = a.get("enc_fm", 1.0)
    m.pred_indep, m.s_per_sample = a.get("pred_indep", False), a.get("s_per_sample", False)
    m.flow_u, m.flow_beta = a.get("flow_u", False), a.get("flow_beta", 0.5)
    m.s_dist, m.s0_frac = a.get("s_dist", "uniform"), a.get("s0_frac", 0.0)
    m.flow_beta_enc = a.get("flow_beta_enc")
    m.enc_sw, m.enc_sw_max = a.get("enc_sw", 0.0), a.get("enc_sw_max", 20.0)
    m.enc_s0, m.enc_zero = a.get("enc_s0", False) or a.get("enc_zero", False), a.get("enc_zero", False)
    m.pred_loss, m.path_grad = a.get("pred_loss", "x"), a.get("path_grad", False)
    m.pred_mse, m.mse_detach, m.mse_uncert = a.get("pred_mse", 0.0), a.get("mse_detach", False), a.get("mse_uncert", False)
    m.act_ada = a.get("seq_act_ada", False)
    return m, data, a


class _Windows(torch.utils.data.Dataset):
    def __init__(self, data, batches, P):
        self.data, self.batches, self.P = data, batches, P

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        pix, act, _ = self.data.get(self.batches[i], P=self.P)
        return pix, act


def _worker_init(_):
    torch.utils.data.get_worker_info().dataset.data._f = None  # each worker opens its own HDF5 handle


def batches_of(data, batches, P):
    """(pixels, actions) for each list of window starts, read ahead by WORKERS processes, in order."""
    if WORKERS == 0:
        for b in batches:
            yield data.get(b, P=P)[:2]
        return
    yield from torch.utils.data.DataLoader(_Windows(data, batches, P), batch_size=None, shuffle=False,
                                           num_workers=WORKERS, worker_init_fn=_worker_init, prefetch_factor=4)


def window_sets(data, H, n, bs, k=3, seed=21):
    ep = data.ep_idx
    end = data.val_starts + FS * H
    ok = data.val_starts[(end < len(ep)) & (ep[np.minimum(end, len(ep) - 1)] == ep[data.val_starts])]
    perm = np.random.RandomState(seed).permutation(ok)
    n = (min(n, len(perm) // k) // bs) * bs
    return [perm[i * n:(i + 1) * n] for i in range(k)]


@torch.no_grad()
def encode(m, data, starts, dev, bs):
    H, D = m.H, m.D
    zs, acts = [], []
    for pix, act in batches_of(data, [starts[i:i + bs] for i in range(0, len(starts), bs)], H):
        with _ac():
            zs.append(m.encode(to_img(pix.flatten(0, 1), dev, size=m.img)).float().view(len(pix), H + 1, D))
        acts.append(act.to(dev))
    return torch.cat(zs), torch.cat(acts)


@torch.no_grad()
def rho_along(m, z, act, E, M, dev, seed):
    """Per-direction loss per unit variance along the fixed basis E, on one window set."""
    H, D = m.H, m.D
    n = len(z)
    g = torch.Generator(device=dev).manual_seed(seed)
    xs = torch.zeros(M, n, D, device=dev)
    for k in range(M):
        for i in range(0, n, 256):
            nz = torch.randn(min(256, n - i), H, D, device=dev, generator=g)
            with _ac():
                xs[k, i:i + 256] = m.predict(z[i:i + 256, :H], act[i:i + 256, :H], nz).float()[:, -1]
    zt = z[:, H].double()
    xm = xs.mean(0).double()
    r = xm - zt
    dx = (xs.double() - xm).reshape(-1, D)
    Rt = r.T @ r / n - (dx.T @ dx / (n * (M - 1))) / M
    zc = zt - zt.mean(0)
    Ct = zc.T @ zc / n
    dg = lambda A: torch.einsum("dk,de,ek->k", E, A, E)
    var = dg(Ct)
    return (dg(Rt) / var.clamp_min(1e-12)).cpu().numpy(), var.cpu().numpy()


def slope_stats(cA, rB, rC, act, clip=None):
    x, y, w = rB[act], rC[act], cA[act]
    if clip is not None:
        x, y = np.clip(x, 0, clip), np.clip(y, 0, clip)
    cv = lambda a, b: float(np.mean((a - a.mean()) * (b - b.mean())))
    vB, vC, cBC = cv(x, x), cv(y, y), cv(x, y)
    return {"var_B": vB, "var_C": vC, "cov_BC": cBC, "reliability": cBC / math.sqrt(max(vB * vC, 1e-300)),
            "attenuation": cBC / max(vB, 1e-300), "slope_ols": cv(w, x) / max(vB, 1e-300),
            "slope_iv": cv(w, y) / cBC if abs(cBC) > 1e-300 else float("nan"), "n": int(act.sum())}


@torch.no_grad()
def sigreg_mean(sigreg, zw, bs, seed0):
    vals = []
    for b, i in enumerate(range(0, len(zw), bs)):
        torch.manual_seed(seed0 + b)  # the same projections for every perturbation of this batch
        vals.append(float(sigreg(zw[i:i + bs].float().transpose(0, 1))))
    return float(np.mean(vals))


@torch.no_grad()
def marginal_cost(sigreg, z, bs, n_dirs=12, delta=0.1):
    """dS/dc_k along the eigendirections of z's own covariance (all frames), central differences."""
    n, T, D = z.shape
    za = z.reshape(-1, D).double()
    mu = za.mean(0)
    C = (za - mu).T @ (za - mu) / len(za)
    c, E = torch.linalg.eigh(C)
    c, E = c.flip(0), E.flip(1)
    act = (c > 1e-3 * c.mean()).nonzero().flatten()
    ks = sorted(set(int(act[int(j)]) for j in np.linspace(0, len(act) - 1, n_dirs)))
    zc = z.double() - mu
    S0 = sigreg_mean(sigreg, z, bs, 7000)
    out = []
    for k in ks:
        e = E[:, k]
        p = (zc @ e)[..., None] * e  # component along e_k
        sp = sigreg_mean(sigreg, (z.double() + (math.sqrt(1 + delta) - 1) * p).float(), bs, 7000)
        sm = sigreg_mean(sigreg, (z.double() + (math.sqrt(1 - delta) - 1) * p).float(), bs, 7000)
        out.append({"k": k, "c": float(c[k]), "dS_dc": (sp - sm) / (2 * delta * float(c[k]))})
    cs, ds = np.array([o["c"] for o in out]), np.array([o["dS_dc"] for o in out])
    sl = float(np.polyfit(cs, ds, 1)[0]) if len(cs) >= 3 else float("nan")
    m1, m2 = float(c.mean()), float((c ** 2).mean())
    return {"S": S0, "dirs": out, "slope": sl, "kappa_eff": sl * D * (D + 2) / 2, "m1": m1, "m2": m2,
            "participation_ratio": float(c.sum() ** 2 / (c ** 2).sum())}, (c, E, mu)


def adam_stats(m, data, sigreg, dev, bs, T, lam_own, N, train_loss):
    params = [p for n_, p in m.named_parameters() if n_.startswith(("encoder.", "projector.")) and p.requires_grad]
    P = sum(p.numel() for p in params)
    s = {k: torch.zeros(P, device=dev, dtype=torch.float64) for k in ("P", "PP", "S", "SS", "PS")}
    rs = np.random.RandomState(31)
    m.train()
    for pix, act in batches_of(data, [rs.choice(data.train_starts, bs, replace=False) for _ in range(N)], T - 1):
        img, act = to_img(pix.flatten(0, 1), dev, size=m.img), act.to(dev)
        g = []
        for which in (1, 2):  # one forward pass per gradient (fresh SIGReg projections in the second)
            with torch.enable_grad():
                with _ac():
                    out = train_loss(m, img, act, sigreg, 0.0, bs, T)
                g.append(_flat(torch.autograd.grad(out[which], params, allow_unused=True), params).double())
            del out
        gP, gS = g
        s["P"] += gP
        s["PP"] += gP * gP
        s["S"] += gS
        s["SS"] += gS * gS
        s["PS"] += gP * gS
        del g, gP, gS
    mP, mS = s["P"] / N, s["S"] / N
    EPP, ESS, EPS = s["PP"] / N, s["SS"] / N, s["PS"] / N
    f = N / (N - 1)
    varP, varS, covPS = (EPP - mP ** 2) * f, (ESS - mS ** 2) * f, (EPS - mP * mS) * f
    res = {"N": N, "n_params": P, "lam_own": lam_own}
    for space in ("raw", "adam"):
        rows = []
        for lp in sorted(set(LAM_SWEEP + (lam_own,))):
            v = (EPP + 2 * lp * EPS + lp ** 2 * ESS).clamp_min(1e-30) if space == "adam" else torch.ones_like(EPP)
            sig2 = float(((mP ** 2 - varP / N) / v).sum())
            noise_pred = float((varP / v).sum())
            noise_sig = float((varS / v).sum())
            noise_tot = float(((varP + lp ** 2 * varS + 2 * lp * covPS) / v).sum())
            rows.append({"lam": lp, "signal_sq": sig2, "noise_pred_sq": noise_pred, "noise_sigreg_sq": noise_sig,
                         "noise_total_sq": noise_tot,
                         "snr_step": math.sqrt(max(sig2, 0) / max(noise_tot, 1e-300)),
                         "snr_momentum": math.sqrt(max(sig2, 0) / max(MOM * noise_tot, 1e-300)),
                         "nu": lp * math.sqrt(noise_sig) / math.sqrt(max(sig2, 1e-300))})
        crit = None
        for a_, b_ in zip(rows, rows[1:]):  # first crossing of the momentum SNR through 1, log-interpolated
            if a_["snr_momentum"] >= 1 > b_["snr_momentum"]:
                la, lb = math.log(a_["lam"]), math.log(b_["lam"])
                ya, yb = math.log(a_["snr_momentum"]), math.log(max(b_["snr_momentum"], 1e-300))
                crit = math.exp(la + (0 - ya) * (lb - la) / (yb - ya))
                break
        res[space] = {"sweep": rows, "lam_crit_momentum_snr_1": crit,
                      "own": [r for r in rows if r["lam"] == lam_own][0]}
    res["sigreg_mean_grad_sq"] = float((mS ** 2 - varS / N).sum())
    res["pred_mean_grad_sq"] = float((mP ** 2 - varP / N).sum())
    return res


def run(out_dir, names, smoke=False):
    from lewm_fm import recalib_bn, train_loss
    from module import SIGReg
    dev = "cuda"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sg = SIGReg(knots=17, num_proj=1024).to(dev)
    fail = 0
    for name in names:
        if not smoke and (out_dir / f"{name}.json").exists():  # a restarted job keeps finished checkpoints
            print(f"{name}: already done, skipped", flush=True)
            continue
        try:
            m, data, a = build(name, dev)
            bs, H, D, lam = a["bs"], a["H"], m.D, a["lam"]
            T = H + 1
            n, M, N = (256, 4, 2) if smoke else (2048, 16, 512)  # N: the noise correction is 1/N of the noise
            kappa, floor, _ = sigreg_consts(sg, bs)
            recalib_bn(m, data, dev)
            m.eval()
            A, B, C = window_sets(data, H, n, bs)
            zA, _ = encode(m, data, A, dev, bs)
            zB, aB = encode(m, data, B, dev, bs)
            zC, aC = encode(m, data, C, dev, bs)
            zt = zA[:, H].double()
            zc = zt - zt.mean(0)
            cA, E = torch.linalg.eigh(zc.T @ zc / len(zt))
            cA, E = cA.flip(0).clamp_min(0), E.flip(1)
            rB, vB = rho_along(m, zB, aB, E, M, dev, 5)
            rC, vC = rho_along(m, zC, aC, E, M, dev, 6)
            cAn = cA.cpu().numpy()
            act = cAn > 1e-3 * cAn.mean()
            res = {"name": name, "lam": lam, "B": bs, "D": D, "n": len(A), "M": M, "kappa": kappa,
                   "slope_pred": -(D + 2) / (2 * kappa * lam), "c_A": cAn.tolist(), "rho_B": rB.tolist(),
                   "rho_C": rC.tolist(), "var_B": vB.tolist(), "var_C": vC.tolist(),
                   "split": slope_stats(cAn, rB, rC, act), "split_clip2": slope_stats(cAn, rB, rC, act, clip=2.0)}
            # 2-3. SIGReg: marginal cost per direction and i.i.d.-batch statistics, real vs Gaussian
            mc_real, (c_all, _, mu_all) = marginal_cost(sg, zA, bs)
            za = zA.reshape(-1, D).double()
            C_all = (za - mu_all).T @ (za - mu_all) / len(za)
            ev = torch.linalg.eigh(C_all)
            sqrtC = ev.eigenvectors @ torch.diag(ev.eigenvalues.clamp_min(0).sqrt()) @ ev.eigenvectors.T
            torch.manual_seed(12)
            zg = (torch.randn(len(zA), T, D, device=dev, dtype=torch.float64) @ sqrtC + mu_all).float()
            mc_gauss, _ = marginal_cost(sg, zg, bs)
            torch.manual_seed(13)
            zi = torch.randn(len(zA), T, D, device=dev)
            res["sigreg"] = {"real_eval_iid": mc_real["S"], "gauss_same_cov": mc_gauss["S"],
                             "gauss_identity": sigreg_mean(sg, zi, bs, 7000), "floor": floor}
            res["marginal_cost"] = {"real": mc_real, "gauss": mc_gauss,
                                    "theory_slope": 2 * kappa / (D * (D + 2))}
            with torch.no_grad():  # the training-time statistic: train-mode BatchNorm, i.i.d.-like batches
                m.train()
                vals = []
                for b, (pix, act_) in enumerate(batches_of(data, [A[i:i + bs] for i in range(0, len(A), bs)], T - 1)):
                    torch.manual_seed(9000 + b)
                    with _ac():
                        vals.append(float(train_loss(m, to_img(pix.flatten(0, 1), dev, size=m.img), act_.to(dev),
                                                     sg, 0.0, bs, T)[2]))
                res["sigreg"]["real_train_iid"] = float(np.mean(vals))
            # 4. Adam's view of the gradients
            res["adam"] = adam_stats(m, data, sg, dev, bs, T, lam, N, train_loss)
            (out_dir / f"{name}.json").write_text(json.dumps(res))
            sp, ad = res["split"], res["adam"]
            print(f"{name}: lam {lam} | rho reliability {sp['reliability']:.3f} attenuation {sp['attenuation']:.3f} | "
                  f"slope OLS {sp['slope_ols']:.2f} IV {sp['slope_iv']:.2f} pred {res['slope_pred']:.2f} | kappa_eff "
                  f"real {mc_real['kappa_eff']:.1f} gauss {mc_gauss['kappa_eff']:.1f} theory {kappa:.1f} | SIGReg "
                  f"train {res['sigreg']['real_train_iid']:.3f} eval {mc_real['S']:.3f} gaussC {mc_gauss['S']:.3f} | "
                  f"momentum SNR at own lam: raw {ad['raw']['own']['snr_momentum']:.2f} adam "
                  f"{ad['adam']['own']['snr_momentum']:.2f} | lam_crit raw {ad['raw']['lam_crit_momentum_snr_1']} "
                  f"adam {ad['adam']['lam_crit_momentum_snr_1']}", flush=True)
            del m
            torch.cuda.empty_cache()
        except Exception as e:  # one bad checkpoint must not stop the others
            fail = 1
            import traceback
            traceback.print_exc()
            print(f"{name}: FAILED {e!r}", flush=True)
    return fail


def summary(out_dir):
    rows = []
    for p in sorted(Path(out_dir).glob("*.json")):
        r = json.loads(p.read_text())
        sp, sc, ad, mc = r["split"], r["split_clip2"], r["adam"], r["marginal_cost"]
        rows.append({"model": r["name"], "lambda": r["lam"],
                     "rho_reliability": round(sp["reliability"], 3), "attenuation": round(sp["attenuation"], 3),
                     "slope_ols": round(sp["slope_ols"], 2), "slope_iv": round(sp["slope_iv"], 2),
                     "slope_iv_rho_clip2": round(sc["slope_iv"], 2), "slope_pred": round(r["slope_pred"], 2),
                     "kappa_eff_real": round(mc["real"]["kappa_eff"], 1), "kappa_eff_gauss": round(mc["gauss"]["kappa_eff"], 1),
                     "kappa_theory": round(r["kappa"], 1),
                     "sigreg_train_iid": round(r["sigreg"]["real_train_iid"], 3),
                     "sigreg_eval_iid": round(r["sigreg"]["real_eval_iid"], 3),
                     "sigreg_gauss_same_cov": round(r["sigreg"]["gauss_same_cov"], 3),
                     "sigreg_gauss_identity": round(r["sigreg"]["gauss_identity"], 3),
                     "snr_mom_raw_own": round(ad["raw"]["own"]["snr_momentum"], 3),
                     "snr_mom_adam_own": round(ad["adam"]["own"]["snr_momentum"], 3),
                     "nu_adam_own": round(ad["adam"]["own"]["nu"], 3),
                     "lam_crit_raw": None if ad["raw"]["lam_crit_momentum_snr_1"] is None else round(ad["raw"]["lam_crit_momentum_snr_1"], 4),
                     "lam_crit_adam": None if ad["adam"]["lam_crit_momentum_snr_1"] is None else round(ad["adam"]["lam_crit_momentum_snr_1"], 4)})
    if not rows:
        print("no results")
        return 1
    keys = list(rows[0])
    dst = REPO / "v2/paper_data/lambda_diag"
    with open(dst.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |" for r in rows]
    md += ["", "Second-round diagnostics (fmjepa/lambda_diag.py). rho reliability / attenuation: split-half correlation and "
           "cov(B, C) / var(B) of rho_k on two disjoint window sets along set A's eigenbasis (kept directions); slopes of c_k "
           "on rho_k: OLS on set B, instrumental variable (set C as instrument), the same with rho clipped at 2, and "
           "water-filling's -(D+2)/(2 kappa lambda). kappa_eff: from the slope of SIGReg's measured marginal cost dS/dc_k "
           "on c_k (real latents; Gaussian latents with the same covariance), Gaussian theory kappa. SIGReg: i.i.d.-like "
           "batches, train-mode (as in training) and eval-mode latents. Momentum SNR: prediction-gradient signal over "
           "total gradient noise after momentum (beta1 = 0.9), raw and Adam-preconditioned, at the checkpoint's weight; "
           "lam_crit: the weight at which it falls through 1 (a prediction for the R2 boundary)."]
    dst.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "run":
        smoke = "--smoke" in sys.argv
        names = [x for x in sys.argv[3:] if x != "--smoke"]
        sys.exit(run(sys.argv[2], names, smoke))
    elif sys.argv[1] == "summary":
        sys.exit(summary(sys.argv[2]))
    else:
        sys.exit(__doc__)
