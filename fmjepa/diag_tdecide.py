"""Does the planning objective PREFER the route that works? On the plan_tele.py teleport episodes (seed 0), score the expert
action sequence (the dataset's own next HZN blocks, which enter the teleport) against 300 random candidate sequences (CEM's
initial distribution, clamped to the action box), with each scorer. Report the expert's rank percentile (0 = best of 301)
and whether it beats the median candidate. If the expert ranks poorly, the objective (model + cost + aggregation) is wrong;
if it ranks well, the failure is in the search (CEM cannot find the narrow teleport entry).
Scorers: LeWM T0 (n1); flow T58 K1 (mean); flow T58 K8 n4 raw-mean; soft tau 140; soft tau 40.
usage: diag_tdecide.py [n_ep]"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch

import plan_tele as PT
from lewm_fm import CKPT
from plan_ogb import load_planner, to_in
from train import FS


@torch.no_grad()
def main(n_ep=20, seed=0, dev="cuda"):
    PT.HZN = 5
    models = {}
    for name in ("T0_det_det", "T58_lam037"):
        ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
        m, data = load_planner(ck, 1, seed, dev)
        models[name] = (m.to(dev).eval(), ck["args"]["H"])
    mu, sd = torch.tensor(data.act_mu, device=dev), torch.tensor(data.act_sd, device=dev)
    lo, hi = ((-1 - mu) / sd).repeat(FS).float(), ((1 - mu) / sd).repeat(FS).float()
    rng = np.random.RandomState(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    pre = 2 * FS
    val_eps = np.where(data.is_val)[0]
    q2 = data.qpos[:, :2]
    jump = np.r_[np.linalg.norm(q2[1:] - q2[:-1], axis=1) > 2, False]
    events = [i for e in val_eps for i in range(int(data.ep_offset[e]) + 25 + pre, int(data.ep_offset[e] + data.ep_len[e]) - 26) if jump[i]]
    events = [events[k] for k in rng.permutation(len(events))]
    scorers = [("LeWM n1", "T0_det_det", 1, 1, "mean", None), ("flow K1", "T58_lam037", 1, 1, "mean", None),
               ("flow K8 n4 raw", "T58_lam037", 8, 4, "mean", None), ("flow K8 n4 soft140", "T58_lam037", 8, 4, "soft", 140.0),
               ("flow K8 n4 soft40", "T58_lam037", 8, 4, "soft", 40.0)]
    ranks = {s[0]: [] for s in scorers}
    CEMMODE = os.environ.get("CEM", "").split(",") if os.environ.get("CEM") else []
    cemres = {k: [] for k in CEMMODE}
    spreads = []
    shrink = []
    TYP = {}
    ZBAR = {}
    for name, (mm, _) in models.items():
        ids = np.random.RandomState(1).choice(np.where(~data.is_val)[0].size and np.arange(len(data.pix)), 512, replace=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ZZ = torch.cat([mm.encode({"pixels": to_in(np.stack([np.asarray(data.pix[j]).transpose(1, 2, 0) for j in ids[k:k + 64]]), dev)[:, None]})["emb"][:, 0].float() for k in range(0, 512, 64)])
        ZBAR[name] = ZZ.mean(0)
        TYP[name] = float((ZZ - ZZ.mean(0)).pow(2).sum(-1).median())
    wall_stats = []
    from vpointmaze import make_env
    env = make_env("teleport"); env.reset(seed=seed, options={"task_id": 1}); u = env.unwrapped

    def enters(t0, plan, m=None, zg=None):  # execute the open-loop plan; did it teleport? (+ actual latent sq. distance to goal at the end)
        u.set_state(data.qpos[t0], data.qvel[t0]); prev = u.get_xy().copy(); tp = False; moved = 0.0; blocked = 0
        for blk in plan:
            for act in (blk.view(FS, data.A) * sd + mu).clamp(-1, 1).cpu().numpy():
                u.step(act); xy = u.get_xy().copy()
                stepd = np.linalg.norm(xy - prev)
                if stepd > 2:
                    tp = True
                else:
                    moved += stepd
                    blocked += int(np.linalg.norm(act) > .5 and stepd < .05)  # strong command, ~no motion = pushing a wall
                prev = xy
        wall_stats.append((m is not None, blocked / (len(plan) * FS), moved))
        if m is None:
            return tp
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ze = m.encode({"pixels": to_in(u.get_ob()[None], dev)[:, None]})["emb"][:, 0].float()[0]
        return tp, float((ze - zg).pow(2).sum())
    k_ev = 0
    while len(ranks["LeWM n1"]) < n_ep:
        i = events[k_ev % len(events)]
        k_ev += 1
        t, g = i - rng.randint(10, 26), i + 1 + rng.randint(10, 26)
        hidx = [t - FS * k for k in range(2, -1, -1)]
        expert = torch.from_numpy(np.stack([data.act[t + FS * b:t + FS * (b + 1)].reshape(-1) for b in range(PT.HZN)])).to(dev).float()
        cand = torch.randn(300, PT.HZN, lo.numel(), device=dev, generator=gen)
        cand = torch.cat([expert[None], cand])
        cand = torch.maximum(torch.minimum(cand, hi), lo)
        ah = torch.from_numpy(np.stack([data.act[j:j + FS].reshape(-1) for j in hidx[:-1]])).to(dev).float()
        for label, name, K, n, agg, tau in scorers:
            m, H = models[name]
            m.K_pred = K
            enc = lambda fr: m.encode({"pixels": to_in(fr, dev)[:, None]})["emb"][:, 0].float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zg = enc(np.asarray(data.pix[g:g + 1]).transpose(0, 2, 3, 1))[0]
                zh = enc(np.stack([np.asarray(data.pix[j]).transpose(1, 2, 0) for j in hidx]))
            c = PT.aggregate(PT.scenario_costs(m, zh, ah, cand, zg, H, n, seed), agg, 0.25, tau)
            ranks[label].append(float((c[1:] < c[0]).float().mean()))  # fraction of random candidates better than expert
            if CEMMODE and label in CEMMODE:  # optimized plan vs expert, under the same scorer + does the plan enter the teleport
                plan = PT.cem(m, zh, ah, zg, H, lo, hi, gen, n, agg, 0.25, seed, S=300, tau=tau)
                cp = PT.aggregate(PT.scenario_costs(m, zh, ah, plan[None], zg, H, n, seed), agg, 0.25, tau)[0]
                ent, d_real_p = enters(t, plan, m, zg)
                ent_e, d_real_e = enters(t, expert, m, zg)
                dp = float(PT.scenario_costs(m, zh, ah, plan[None], zg, H, n, seed).mean())
                # regression-to-the-mean check: distance of the predicted end latent to the data mean vs the actual end latent's
                zbar = ZBAR[name]
                pe = PT.scenario_costs(m, zh, ah, plan[None], zbar, H, n, seed).mean()
                ee = PT.scenario_costs(m, zh, ah, expert[None], zbar, H, n, seed).mean()
                shrink.append((label, float(pe), float(ee), float((zg - zbar).pow(2).sum())))
                if n > 1:  # scenario spread (variance of the per-scenario costs) on the plan vs the expert
                    sp = float(PT.scenario_costs(m, zh, ah, plan[None], zg, H, 8, seed + 1).std())
                    se = float(PT.scenario_costs(m, zh, ah, expert[None], zg, H, 8, seed + 1).std())
                    sr = float(PT.scenario_costs(m, zh, ah, cand[1:65], zg, H, 8, seed + 1).std(0).median())
                    spreads.append((sp, se, sr))
                de = float(PT.scenario_costs(m, zh, ah, expert[None], zg, H, n, seed).mean())
                cemres[label].append((float(cp < c[0]), ent, ent_e, dp, d_real_p, de, d_real_e))
    for label, v in cemres.items():
        v = np.array(v, dtype=float)
        print(f"{label:22s} CEM plan scored better than expert {v[:, 0].mean():.2f} | CEM plan enters teleport {v[:, 1].mean():.2f} | "
              f"expert enters {v[:, 2].mean():.2f}", flush=True)
        print(f"{label:22s}   goal sq. dist at plan end, median PREDICTED vs ACTUAL: CEM plan {np.median(v[:, 3]):.0f} vs "
              f"{np.median(v[:, 4]):.0f} | expert {np.median(v[:, 5]):.0f} vs {np.median(v[:, 6]):.0f}; "
              f"actual: CEM plan closer than expert in {np.mean(v[:, 4] < v[:, 6]):.2f}", flush=True)
    for lab in sorted(set(x[0] for x in shrink)):
        v = np.array([x[1:] for x in shrink if x[0] == lab])
        nm = "T0_det_det" if lab.startswith("LeWM") else "T58_lam037"
        print(f"{lab:22s} sq. dist to DATA-MEAN latent: predicted end CEM plan {np.median(v[:, 0]):.0f} | expert {np.median(v[:, 1]):.0f} | "
              f"goal {np.median(v[:, 2]):.0f} | typical real frame {TYP[nm]:.0f}", flush=True)
    if wall_stats:
        w = np.array([x[1:] for x in wall_stats if x[0]])
        if len(w):
            print(f"plans executed (CEM + expert alternating): blocked-step fraction CEM {np.median(w[0::2, 0]):.2f} vs expert "
                  f"{np.median(w[1::2, 0]):.2f}; path length CEM {np.median(w[0::2, 1]):.1f} vs expert {np.median(w[1::2, 1]):.1f}", flush=True)
    if spreads:
        sp = np.array(spreads)
        print(f"flow scenario-cost std (8 scenarios): CEM plan median {np.median(sp[:, 0]):.0f} | expert {np.median(sp[:, 1]):.0f} | "
              f"random candidates {np.median(sp[:, 2]):.0f}; CEM plan spread > expert in {np.mean(sp[:, 0] > sp[:, 1]):.2f}", flush=True)
    for label in ranks:
        r = np.array(ranks[label])
        print(f"{label:22s} expert rank percentile: median {np.median(r):.2f}  mean {r.mean():.2f}  "
              f"frac episodes expert in top 10% {np.mean(r < .1):.2f}  beats median {np.mean(r < .5):.2f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
