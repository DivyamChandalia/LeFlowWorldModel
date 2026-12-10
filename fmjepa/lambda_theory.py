"""Measurements for the SIGReg-weight theory (docs/lambda_theory.md).

Model (docs/lambda_theory.md): the latent covariance C has eigenpairs (c_k, e_k); along e_k the prediction loss costs
rho_k per unit of variance, rho_k = e_k' R e_k / c_k with R the second moment of the prediction residual. SIGReg
(Epps-Pulley statistic of B samples on random unit projections, weights W_j at knots t_j) expands to second order as
    S(C) = S_0 + kappa/2 [ (m1 - 1)^2 + 2 (m2 - m1^2) / (D + 2) ],   m1 = tr C / D,  m2 = tr C^2 / D,
with kappa = B sum_j W_j t_j^4 exp(-t_j^2) / 2 and S_0 = sum_j W_j (1 - exp(-t_j^2)) (the value for exactly N(0, I)
latents). Minimising mean_k(rho_k c_k) + lambda S over the spectrum is solved by water-filling:
    c_k = (D + 2) / (2 kappa lambda) (mu - rho_k)_+,   sum_k (mu - rho_k)_+ + 2 mu = 2 kappa lambda.
measure() returns every quantity in these formulas for a model (spectrum, per-direction rho, the water level, the
SIGReg statistic split into floor / anisotropy / non-Gaussianity) plus the encoder-gradient signal and noise of the
two loss terms, which the large-lambda analysis uses.

usage, from the repository root:
  python fmjepa/lambda_theory.py constants OUT.json              kappa, S_0, the collapse value; Monte-Carlo checks of S(C)
  python fmjepa/lambda_theory.py ckpt OUT_DIR NAME [NAME ...]     measure saved checkpoints ($FMJEPA_CKPT/NAME.pt)
In training, lewm_fm.py --theory_eval calls measure() at every evaluation and appends to <run>/theory.jsonl."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from train import FS, eff_rank, to_img  # noqa: E402


def _ac():
    return torch.autocast("cuda", dtype=torch.bfloat16)


# ----------------------------------------------------------------------------- SIGReg in closed form
def sigreg_consts(sigreg, B):
    """kappa = psi''(1) (curvature of the statistic in the projected variance), S_0 (floor: N(0, 1) samples),
    saturation (all latents equal: the collapse value)."""
    t, W = sigreg.t.double(), sigreg.weights.double()
    phi = torch.exp(-t ** 2 / 2)
    kappa = float(B * (W * t ** 4 * torch.exp(-t ** 2)).sum() / 2)
    floor = float((W * (1 - torch.exp(-t ** 2))).sum())
    sat = float(B * (W * (1 - phi) ** 2).sum())
    return kappa, floor, sat


def sigreg_gauss(c, sigreg, B, n_u=4096, seed=0):
    """Expected statistic for Gaussian latents with covariance eigenvalues c (zero mean), no Taylor expansion:
    mean over random unit u of  B sum_j W_j (exp(-v t_j^2 / 2) - exp(-t_j^2 / 2))^2 + sum_j W_j (1 - exp(-v t_j^2)),
    v = u' C u (population term + finite-sample term). Also returns the second-order formula."""
    c = c.double()
    D = len(c)
    t, W = sigreg.t.double().to(c.device), sigreg.weights.double().to(c.device)
    g = torch.Generator(device=c.device).manual_seed(seed)
    u = torch.randn(n_u, D, device=c.device, generator=g, dtype=torch.float64)
    u = u / u.norm(dim=1, keepdim=True)
    v = (u ** 2 * c).sum(1)
    pop = B * (W * (torch.exp(-v[:, None] * t ** 2 / 2) - torch.exp(-t ** 2 / 2)) ** 2).sum(1)
    fin = (W * (1 - torch.exp(-v[:, None] * t ** 2))).sum(1)
    kappa, floor, _ = sigreg_consts(sigreg, B)
    m1, m2 = float(c.mean()), float((c ** 2).mean())
    quad = floor + kappa / 2 * ((m1 - 1) ** 2 + 2 * (m2 - m1 ** 2) / (D + 2))
    return {"exact": float((pop + fin).mean()), "exact_population": float(pop.mean()), "quadratic": quad,
            "quad_scale_term": kappa / 2 * (m1 - 1) ** 2, "quad_anisotropy_term": kappa / 2 * 2 * (m2 - m1 ** 2) / (D + 2)}


def water_level(rho, kappa, lam):
    """mu solving sum_k (mu - rho_k)_+ + 2 mu = 2 kappa lambda (bisection; the left side is increasing in mu)."""
    rho = np.asarray(rho, dtype=np.float64)
    lo, hi = 0.0, kappa * lam + 1e-12
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.clip(mid - rho, 0, None).sum() + 2 * mid < 2 * kappa * lam:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ----------------------------------------------------------------------------- measurements on a model
def _val_starts(data, n, H, seed=3):
    ep = data.ep_idx
    end = data.val_starts + FS * H  # the window must stay inside the data and inside one episode
    ok = data.val_starts[(end < len(ep)) & (ep[np.minimum(end, len(ep) - 1)] == ep[data.val_starts])]
    return np.sort(np.random.RandomState(seed).choice(ok, min(n, len(ok)), replace=False))


def _flat(gs, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).float() for g, p in zip(gs, params)])


def _grad_probe(model, data, sigreg, dev, bs, T, train_loss, seed=17):
    """Encoder (ViT + projector) gradients of the prediction loss and of the SIGReg statistic on two independent
    training batches, SIGReg twice per batch with independent projections. Signal |E g|^2 is estimated by the inner
    product of two independent draws, noise by half the squared difference."""
    params = [p for n, p in model.named_parameters() if n.startswith(("encoder.", "projector.")) and p.requires_grad]
    rs = np.random.RandomState(seed)
    gp, gs = [], []
    model.train()
    for _ in range(2):
        st = rs.choice(data.train_starts, bs, replace=False)
        pix, act, _ = data.get(st, P=T - 1)
        img, act = to_img(pix.flatten(0, 1), dev, size=model.img), act.to(dev)
        g = []
        # one forward pass per gradient: a compiled backward (donated buffers) refuses retain_graph. Passes 2 and 3 see
        # the same latents (same batch, train-mode BatchNorm, no dropout) with independent SIGReg projections.
        for which in (1, 2, 2):
            with torch.enable_grad():
                with _ac():
                    out = train_loss(model, img, act, sigreg, 0.0, bs, T)
                g.append(_flat(torch.autograd.grad(out[which], params, allow_unused=True), params))
            del out
        gp.append(g[0])
        gs.append((g[1], g[2]))
    (p1, p2), ((s11, s12), (s21, s22)) = gp, gs
    dot = lambda a, b: float((a.double() * b.double()).sum())
    cos = lambda a, b: dot(a, b) / math.sqrt(max(dot(a, a) * dot(b, b), 1e-300))
    return {"n_params": int(p1.numel()),
            "pred_rms": math.sqrt((dot(p1, p1) + dot(p2, p2)) / 2),
            "pred_signal_sq": dot(p1, p2), "pred_noise": math.sqrt(dot(p1 - p2, p1 - p2) / 2),
            "sigreg_rms": math.sqrt((dot(s11, s11) + dot(s21, s21)) / 2),
            "sigreg_signal_sq": dot(s11, s22), "sigreg_noise": math.sqrt(dot(s11 - s22, s11 - s22) / 2),
            "sigreg_proj_noise": math.sqrt(dot(s11 - s12, s11 - s12) / 2),
            "cos_pred_pred": cos(p1, p2), "cos_sigreg_sigreg_other_batch": cos(s11, s22),
            "cos_sigreg_sigreg_same_batch": cos(s11, s12), "cos_pred_sigreg": (cos(p1, s11) + cos(p2, s21)) / 2}


def measure(model, data, dev, sigreg, lam, bs, T, train_loss, recalib_bn, n=2048, M=8, grads=True):
    """All quantities of the theory for one model (see the module docstring). Restores the RNG state and leaves the
    model in train mode."""
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
    H, D = model.H, model.D
    n = (n // bs) * bs
    res = {}
    with torch.no_grad():
        recalib_bn(model, data, dev)
        model.eval()
        starts = _val_starts(data, n, H)
        n = (len(starts) // bs) * bs
        starts = starts[:n]
        zs, acts = [], []
        for i in range(0, n, bs):
            pix, act, _ = data.get(starts[i:i + bs], P=H)
            with _ac():
                zs.append(model.encode(to_img(pix.flatten(0, 1), dev, size=model.img)).float().view(len(pix), H + 1, D))
            acts.append(act.to(dev))
        z, act = torch.cat(zs), torch.cat(acts)
        zt = z[:, H].double()
        zc = zt - zt.mean(0)
        C = zc.T @ zc / n
        c, E = torch.linalg.eigh(C)
        c, E = c.flip(0).clamp_min(0), E.flip(1)  # descending
        za = z.reshape(-1, D).double()
        mean_all = za.mean(0)
        C_all = (za - mean_all).T @ (za - mean_all) / len(za)
        c_all = torch.linalg.eigvalsh(C_all).flip(0).clamp_min(0)
        # 1-step predictions: M samples per window; residual second moment of their mean, minus the Monte-Carlo part
        g = torch.Generator(device=dev).manual_seed(5)
        xs = torch.zeros(M, n, D, device=dev)
        for m in range(M):
            for i in range(0, n, 256):
                nz = torch.randn(min(256, n - i), H, D, device=dev, generator=g)
                with _ac():
                    xs[m, i:i + 256] = model.predict(z[i:i + 256, :H], act[i:i + 256, :H], nz).float()[:, -1]
        xm = xs.mean(0).double()
        r = xm - zt
        R = r.T @ r / n
        dx = (xs.double() - xm).reshape(-1, D)
        Sig = dx.T @ dx / (n * (M - 1))  # the model's predictive covariance
        R_true = R - Sig / M
        cpos = c.clamp_min(1e-12)
        diag = lambda A: torch.einsum("dk,de,ek->k", E, A, E)
        rho_mean = diag(R_true) / cpos
        pvar = diag(Sig) / cpos
        rho_copy = diag((z[:, H - 1].double() - zt).T @ (z[:, H - 1].double() - zt) / n) / cpos
        # SIGReg on the real latents and on Gaussian latents with the same covariance / with the identity
        torch.manual_seed(11)
        s_real = float(np.mean([float(sigreg(z[i:i + bs].transpose(0, 1))) for i in range(0, n, bs)]))
        ev = torch.linalg.eigh(C_all)
        sqrtC = ev.eigenvectors @ torch.diag(ev.eigenvalues.clamp_min(0).sqrt()) @ ev.eigenvectors.T
        torch.manual_seed(12)
        s_gc = float(np.mean([float(sigreg((torch.randn(bs, H + 1, D, device=dev, dtype=torch.float64) @ sqrtC
                                            + mean_all).float().transpose(0, 1))) for _ in range(n // bs)]))
        torch.manual_seed(13)
        s_gi = float(np.mean([float(sigreg(torch.randn(H + 1, bs, D, device=dev))) for _ in range(n // bs)]))
    # per-direction training loss (the logged prediction loss split over e_k): the loss pass on validation windows
    with torch.no_grad():
        model.train()
        model.stash_residual = True
        Lr = torch.zeros(D, D, device=dev, dtype=torch.float64)
        Ct = torch.zeros(D, D, device=dev, dtype=torch.float64)
        mt = torch.zeros(D, device=dev, dtype=torch.float64)
        cnt = 0
        torch.manual_seed(14)
        for i in range(0, n, bs):
            pix, a, _ = data.get(starts[i:i + bs], P=T - 1)
            with _ac():
                train_loss(model, to_img(pix.flatten(0, 1), dev, size=model.img), a.to(dev), sigreg, 0.0, bs, T)
            uh, tg = (x.double() for x in model.stash_out)
            Lr += (uh - tg).T @ (uh - tg)
            Ct += tg.T @ tg
            mt += tg.sum(0)
            cnt += len(tg)
        model.stash_residual = False
        model.stash_out = None
        Lr, mt = Lr / cnt, mt / cnt
        Ct = Ct / cnt - torch.outer(mt, mt)
        c_loss = diag(Ct)  # variance of the loss pass's targets (all H target positions) along e_k
        rho_loss = diag(Lr) / c_loss.clamp_min(1e-12)
    kappa, floor, sat = sigreg_consts(sigreg, bs)
    gauss = sigreg_gauss(c_all, sigreg, bs)
    act_mask = (c > 1e-3 * c.mean()).cpu().numpy()
    rho_np, c_np = rho_mean.cpu().numpy(), c.cpu().numpy()
    alpha = 2 * kappa * lam / (D + 2)
    mu_k = rho_np + alpha * c_np
    mu_pred = water_level(rho_np, kappa, lam)
    c_pred = np.clip(mu_pred - rho_np, 0, None) / alpha
    if act_mask.sum() >= 3:  # least-squares slope of c_k on rho_k over the active directions (water-filling: -1/alpha)
        sl, ic = np.polyfit(rho_np[act_mask], c_np[act_mask], 1)
    else:
        sl = ic = float("nan")
    pr = lambda x: float(x.sum() ** 2 / max((x ** 2).sum(), 1e-300))
    res.update({
        "n": n, "M": M, "D": D, "B": bs, "lam": lam, "kappa": kappa, "sigreg_floor": floor, "sigreg_saturation": sat,
        "c": c_np.tolist(), "rho_mean": rho_np.tolist(), "rho_loss": rho_loss.cpu().numpy().tolist(),
        "rho_copy": rho_copy.cpu().numpy().tolist(), "pred_var": pvar.cpu().numpy().tolist(),
        "c_loss": c_loss.cpu().numpy().tolist(), "c_all": c_all.cpu().numpy().tolist(),
        "m1": float(c_all.mean()), "m2": float((c_all ** 2).mean()), "mean_sq": float((mean_all ** 2).mean()),
        "participation_ratio": pr(c_all), "effrank_rankme": eff_rank(zt.float()),
        "pred_loss_per_dim": float(torch.diagonal(Lr).mean()), "mean_residual_per_dim": float(torch.diagonal(R_true).mean()),
        "sigreg_real": s_real, "sigreg_gauss_same_cov": s_gc, "sigreg_gauss_identity": s_gi,
        "sigreg_gauss_formula": gauss,
        "alpha": alpha, "n_active": int(act_mask.sum()),
        "mu_k_median": float(np.median(mu_k[act_mask])) if act_mask.any() else float("nan"),
        "mu_k_q25": float(np.quantile(mu_k[act_mask], 0.25)) if act_mask.any() else float("nan"),
        "mu_k_q75": float(np.quantile(mu_k[act_mask], 0.75)) if act_mask.any() else float("nan"),
        "mu_pred": mu_pred, "n_active_pred": int((c_pred > 0).sum()), "pr_pred": pr(c_pred) if c_pred.any() else 0.0,
        "slope_fit": float(sl), "intercept_fit": float(ic), "slope_pred": -1 / alpha,
        "d_eff": float(np.clip(1 - rho_np, 0, None).sum()),
        "lam_wf": float((2 + np.clip(1 - rho_np, 0, None).sum()) / (2 * kappa)),
        "lam_wf_loss": float((2 + np.clip(1 - rho_loss.cpu().numpy(), 0, None).sum()) / (2 * kappa)),
    })
    if grads:
        res["grad"] = _grad_probe(model, data, sigreg, dev, bs, T, train_loss)
    model.train()
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state)
    return res


# ----------------------------------------------------------------------------- command line
def constants(out):
    from module import SIGReg
    dev = "cuda"
    torch.manual_seed(0)
    sg = SIGReg(knots=17, num_proj=1024).to(dev)
    B, D, T, reps = 128, 192, 4, 64
    kappa, floor, sat = sigreg_consts(sg, B)
    res = {"B": B, "D": D, "kappa": kappa, "floor": floor, "saturation": sat, "rank": [], "scale": [], "decay": []}

    def mc(c):
        v = [float(sg(torch.randn(T, B, D, device=dev) * c.sqrt().float())) for _ in range(reps)]
        return float(np.mean(v)), float(np.std(v) / math.sqrt(reps))

    def row(c, **k):
        m, se = mc(c)
        return {**k, "sigreg_mc": m, "se": se, **sigreg_gauss(c, sg, B), "participation_ratio":
                float(c.sum() ** 2 / max(float((c ** 2).sum()), 1e-300))}

    for r in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192):  # rank r, trace D
        c = torch.zeros(D, device=dev, dtype=torch.float64)
        c[:r] = D / r
        res["rank"].append(row(c, r=r))
    for s in (0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 4.0):  # isotropic scale
        res["scale"].append(row(torch.full((D,), s, device=dev, dtype=torch.float64), scale=s))
    for p in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):  # power-law spectra c_k ~ k^-p, trace D
        c = torch.arange(1, D + 1, device=dev, dtype=torch.float64) ** -p
        res["decay"].append(row(c * D / c.sum(), power=p))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"kappa {kappa:.3f}  floor {floor:.4f}  saturation {sat:.3f}")
    for k in ("rank", "scale", "decay"):
        for x in res[k]:
            key = [kk for kk in ("r", "scale", "power") if kk in x][0]
            print(f"{k} {key}={x[key]}: MC {x['sigreg_mc']:.3f} +- {x['se']:.3f} | exact {x['exact']:.3f} | "
                  f"quadratic {x['quadratic']:.3f}")


def ckpts(out_dir, names):
    import os
    from lewm_fm import CKPT, LeWMFM, make_data, recalib_bn, train_loss
    from module import SIGReg
    dev = "cuda"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sg = SIGReg(knots=17, num_proj=1024).to(dev)
    fail = 0
    datas = {}
    for name in names:
        try:
            ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
            a = ck["args"]
            if (a["data"], a["H"]) not in datas:
                datas[(a["data"], a["H"])] = make_data(a["data"], a["H"])
            data = datas[(a["data"], a["H"])]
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
            T = a["H"] + 1
            r = measure(m, data, dev, sg, a["lam"], a["bs"], T, train_loss, recalib_bn)
            r.update({"name": name, "data": a["data"], "teleport_data": os.environ.get("FMJEPA_TELEPORT_DATA")})
            (out_dir / f"{name}.json").write_text(json.dumps(r))
            gr = r["grad"]
            print(f"{name}: lam {a['lam']} | rank(PR) {r['participation_ratio']:.1f} active {r['n_active']} | "
                  f"mu median {r['mu_k_median']:.3f} pred {r['mu_pred']:.3f} | slope {r['slope_fit']:.2f} vs "
                  f"{r['slope_pred']:.2f} | lam_wf {r['lam_wf']:.3f} | SIGReg real {r['sigreg_real']:.3f} gaussC "
                  f"{r['sigreg_gauss_same_cov']:.3f} gaussI {r['sigreg_gauss_identity']:.3f} formula "
                  f"{r['sigreg_gauss_formula']['exact']:.3f} | grad pred {gr['pred_rms']:.3g} sigreg noise "
                  f"{gr['sigreg_noise']:.3g}", flush=True)
            del m, ck
            torch.cuda.empty_cache()
        except Exception as e:  # one bad checkpoint must not stop the others
            fail = 1
            print(f"{name}: FAILED {e!r}", flush=True)
    return fail


if __name__ == "__main__":
    if sys.argv[1] == "constants":
        constants(sys.argv[2])
    elif sys.argv[1] == "ckpt":
        sys.exit(ckpts(sys.argv[2], sys.argv[3:]))
    else:
        sys.exit(__doc__)
