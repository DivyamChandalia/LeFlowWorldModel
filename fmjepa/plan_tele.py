"""Teleport-crossing planning with an H-frame history and scenario-based candidate scoring.

History as plan_pusht.py: the last H frames at the model's time scale (one per FS-step action block) plus the executed
action blocks between them (the old plan_ogb.py planned from 1 frame, the bug fixed on Push-T).

Scenario scoring (user's idea: pick the action sequence that is best across the futures the flow model can produce):
every CEM candidate is rolled out under N scenarios; scenario n uses one noise draw shared by ALL candidates (common
random numbers), so candidates are compared in the same possible worlds. Per-scenario cost = squared latent distance
of the last predicted step to the goal. Aggregation (--agg):
  mean : expected cost (risk-neutral)
  cvar : mean of the worst ceil(alpha*N) scenario costs (robust; alpha = --alpha)
  max  : worst case
N = 1 with a deterministic model is LeWM's planner. Compute-matched LeWM: --cem_samples 300*N.

Protocol (as chain_TPPLAN.sh): teleport events in val episodes, start 10-25 steps before the jump, goal frame 11-26
steps after it, budget 100 env steps, CEM 300x30 top-30 horizon 5 blocks, replan every --replan blocks.
Success = agent xy within the env goal tolerance at any step.

usage: plan_tele.py <run> [--n 8] [--agg mean|cvar|max] [--alpha .25] [--K_pred 4] [--episodes 50] [--seed 0] [--tag x]"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lewm_fm import CKPT  # noqa: E402
from plan_ogb import load_planner, to_in  # noqa: E402
from train import FS  # noqa: E402

HZN = 5  # overridden by --hzn


def reset_trial(env, seed, states_only=False):
    # The visual model lacks the target geometry used by the state-mode reset.
    env.unwrapped._ob_type = "pixels"
    env.reset(seed=seed, options={"task_id": 1})
    if states_only:
        env.unwrapped._ob_type = "states"


@torch.no_grad()
def scenario_costs(model, zh, ah, cand, zg, H, n, base_seed):
    """zh (Hh, D) history latents, ah (Hh-1, A10) executed blocks between them, cand (S, HZN, A10).
    Returns (n, S): last-step squared distance to the goal under each scenario (CRN across candidates)."""
    S = cand.shape[0]
    acts = torch.cat([ah[None].expand(S, -1, -1), cand], 1) if len(ah) else cand
    out = []
    for k in range(n):
        model.seed = base_seed + 7919 * k  # scenario k: same noise for every candidate
        emb = zh[None].expand(S, -1, -1)
        for _ in range(HZN):
            T = emb.shape[1]
            a_win, e_win = acts[:, T - min(T, H):T], emb[:, -min(T, H):]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nxt = model.predict(e_win, model.action_encoder(a_win)).float()[:, -1:]
            emb = torch.cat([emb, nxt], 1)
        out.append((emb[:, -1] - zg).pow(2).sum(-1))
    model.seed = base_seed
    return torch.stack(out)


def aggregate(c, agg, alpha, tau=None):
    if agg == "soft":  # expected bounded utility: cost = -E_k exp(-d_k / tau); far/invalid scenarios count ~0, not as huge penalties
        m = c.mean(0)  # tiny tie-breaker for candidates with no near scenario (all utilities ~0): expected distance
        return -torch.exp(-c / tau).mean(0) + 1e-3 * m / (m.mean() + 1e-8)
    if agg == "mean" or c.shape[0] == 1:
        return c.mean(0)
    if agg == "max":
        return c.max(0).values
    k = max(1, math.ceil(alpha * c.shape[0]))  # cvar: mean of the k worst scenarios
    return c.topk(k, dim=0).values.mean(0)


PRIOR = None  # (alpha, mean (HZN*A), precision) of the dataset's action-sequence Gaussian, set in main


def prior_pen(c):  # Mahalanobis distance of candidate action sequences under the data prior, z-scored across candidates
    a, mu_p, P = PRIOR
    x = c.reshape(len(c), -1) - mu_p
    m = (x @ P * x).sum(-1)
    return a * (m - m.mean()) / (m.std() + 1e-8)


@torch.no_grad()
def cem(model, zh, ah, zg, H, lo, hi, gen, n, agg, alpha, base_seed, S=300, iters=30, topk=30, tau=None):
    A = lo.numel()
    mean = torch.zeros(HZN, A, device=zh.device)
    std = torch.ones(HZN, A, device=zh.device)
    for _ in range(iters):
        c = torch.randn(S, HZN, A, device=zh.device, generator=gen) * std + mean
        c[0] = mean
        c = torch.maximum(torch.minimum(c, hi), lo)
        cost = aggregate(scenario_costs(model, zh, ah, c, zg, H, n, base_seed), agg, alpha, tau)
        if PRIOR is not None:  # cost z-scored too, so the prior weight is scale-free
            cost = (cost - cost.mean()) / (cost.std() + 1e-8) + prior_pen(c)
        el = c[torch.topk(cost, topk, largest=False).indices]
        mean, std = el.mean(0), el.std(0)
    return mean


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=1, help="scenarios per candidate")
    ap.add_argument("--agg", default="mean", choices=["mean", "cvar", "max", "soft"])
    ap.add_argument("--tau", type=float, default=None, help="soft: utility scale (default: median latent sq. distance of dataset frames 10 env steps apart)")
    ap.add_argument("--hzn", type=int, default=5, help="planning horizon in FS-step blocks")
    ap.add_argument("--prior", type=float, default=0.0, help="weight of the data-support action prior (Mahalanobis, z-scored)")
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--K_pred", type=int, default=None)
    ap.add_argument("--hist", type=int, default=3)
    ap.add_argument("--cem_samples", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--replan", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--goal-set", type=Path, help="replay-verified teleport-required goals from teleport_goals.py")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "runs/plan_tele")
    args = ap.parse_args()
    global HZN, PRIOR
    HZN = args.hzn
    dev = "cuda"
    ck = torch.load(CKPT / f"{args.run}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    model, data = load_planner(ck, args.K_pred or a.get("K_pred", 4), args.seed, dev)
    model = model.to(dev).eval()
    H = a["H"]
    mu, sd = torch.tensor(data.act_mu, device=dev), torch.tensor(data.act_sd, device=dev)
    lo, hi = ((-1 - mu) / sd).repeat(FS).float(), ((1 - mu) / sd).repeat(FS).float()
    if args.prior > 0:  # Gaussian over the dataset's HZN-block action sequences (normalized actions)
        prng = np.random.RandomState(7)
        tr = np.where(~data.is_val)[0]
        X = []
        while len(X) < 20000:
            e = prng.choice(tr)
            o, L = int(data.ep_offset[e]), int(data.ep_len[e])
            if L > HZN * FS + 1:
                j = o + prng.randint(0, L - HZN * FS)
                X.append(data.act[j:j + HZN * FS].reshape(-1))
        X = torch.from_numpy(np.stack(X)).to(dev).float()
        mu_p = X.mean(0)
        C = torch.cov((X - mu_p).T) + 1e-3 * torch.eye(X.shape[1], device=dev)
        PRIOR = (args.prior, mu_p, torch.linalg.inv(C))
        print(f"action prior: {X.shape[1]}-dim Gaussian over {len(X)} dataset sequences, weight {args.prior}", flush=True)
    from vpointmaze import make_env
    env = make_env("teleport")
    u = env.unwrapped
    goal_set = None
    if args.goal_set:
        goal_set = json.loads(args.goal_set.read_text())
        if (goal_set["budget"], goal_set["history"]) != (args.budget, args.hist):
            ap.error("goal set and planner must use the same budget and history")
        if len(goal_set["goals"]) < args.episodes:
            ap.error("goal set contains fewer goals than requested episodes")
    reset_trial(env, args.seed, states_only=goal_set is not None)
    tol = u._goal_tol
    rng = np.random.RandomState(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    enc = lambda frames: model.encode({"pixels": to_in(frames, dev)[:, None]})["emb"][:, 0].float()  # (N,64,64,3) uint8
    pre = (args.hist - 1) * FS
    tau = args.tau
    if args.agg == "soft" and tau is None:  # one replanning interval of progress ~ 10 env steps
        crng = np.random.RandomState(123)
        tr = np.where(~data.is_val)[0]
        I = []
        while len(I) < 256:
            e = crng.choice(tr)
            o, L = int(data.ep_offset[e]), int(data.ep_len[e])
            if L > 12:
                I.append(o + crng.randint(0, L - 11))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            za = torch.cat([enc(np.stack([np.asarray(data.pix[j]).transpose(1, 2, 0) for j in I[k:k + 64]])) for k in range(0, 256, 64)])
            zb = torch.cat([enc(np.stack([np.asarray(data.pix[j + 10]).transpose(1, 2, 0) for j in I[k:k + 64]])) for k in range(0, 256, 64)])
        tau = float((za - zb).pow(2).sum(-1).median())
        print(f"soft utility tau = {tau:.1f} (median sq. latent distance, 10 env steps apart)", flush=True)
    val_eps = np.where(data.is_val)[0]
    q2 = data.qpos[:, :2]
    jump = np.r_[np.linalg.norm(q2[1:] - q2[:-1], axis=1) > 2, False]
    events = [i for e in val_eps for i in range(int(data.ep_offset[e]) + 25 + pre, int(data.ep_offset[e] + data.ep_len[e]) - 26)
              if jump[i]]
    events = [events[k] for k in rng.permutation(len(events))]
    if goal_set is not None:
        events = goal_set["goals"][:args.episodes]
    print("teleport events in val:", len(events), flush=True)
    tin = np.array(u._teleport_info["teleport_in_xys"])
    exits = np.asarray(u._teleport_info["teleport_out_xys"])
    succ, dists, k_ev, tele, mind, land = [], [], 0, [], [], []
    trials = []
    while len(succ) < args.episodes and k_ev < 2 * len(events):
        i = events[k_ev % len(events)]
        k_ev += 1
        if goal_set is None:
            t, g = i - rng.randint(10, 26), i + 1 + rng.randint(10, 26)
        else:
            t, g = i["start"], i["goal"]
            ep = i["episode"]
            if not data.is_val[ep] or data.ep_idx[t] != ep or data.ep_idx[g] != ep:
                raise ValueError("goal-set row does not belong to its stated validation episode")
            reset_trial(env, args.seed, states_only=True)
            np.random.seed(i["teleport_seed"])
            gen.manual_seed(int(np.random.SeedSequence([args.seed, t, g]).generate_state(1)[0]))
        goal_xy = data.qpos[g, :2]
        if np.linalg.norm(data.qpos[t, :2] - goal_xy) <= tol:
            if goal_set is not None:
                raise ValueError("goal-set row already satisfies its goal at the start")
            continue
        hidx = [t - FS * k for k in range(args.hist - 1, -1, -1)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zg = enc(np.asarray(data.pix[g:g + 1]).transpose(0, 2, 3, 1))[0]
            zh = enc(np.stack([np.asarray(data.pix[j]).transpose(1, 2, 0) for j in hidx]))
        ah = torch.from_numpy(np.stack([data.act[j:j + FS].reshape(-1) for j in hidx[:-1]])).to(dev).float() \
            if args.hist > 1 else torch.zeros(0, FS * data.A, device=dev)
        u.set_state(data.qpos[t], data.qvel[t])
        ok, steps = False, 0
        tp, md, lx, prev = False, np.inf, None, u.get_xy().copy()
        visited_exits, jump_steps = [], []
        while steps < args.budget and not ok:
            plan = cem(model, zh, ah, zg, H, lo, hi, gen, args.n, args.agg, args.alpha, args.seed, S=args.cem_samples, tau=tau)
            for b in range(min(args.replan or HZN, HZN)):
                blk_n = plan[b]
                blk = (blk_n.view(FS, data.A) * sd + mu).clamp(-1, 1)
                for act in blk.cpu().numpy():
                    u.step(act)
                    steps += 1
                    xy = u.get_xy().copy()
                    md = min(md, float(np.linalg.norm(tin - xy, axis=1).min()))
                    if np.linalg.norm(xy - prev) > 2:  # teleported this step
                        tp, lx = True, xy.tolist()
                        visited_exits.append(int(np.linalg.norm(exits - xy, axis=1).argmin()))
                        jump_steps.append(steps)
                    elif goal_set is not None and np.linalg.norm(xy - prev) > goal_set["walk_step_bound"]:
                        raise RuntimeError("Non-teleport simulator step exceeded the benchmark walking bound")
                    prev = xy
                    if np.linalg.norm(u.get_xy() - goal_xy) <= tol:
                        ok = True
                        break
                    if steps >= args.budget:
                        break
                if ok or steps >= args.budget:
                    break
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zn = enc(u.get_ob(ob_type="pixels")[None])
                zh = torch.cat([zh, zn], 0)[-args.hist:]
                ah = torch.cat([ah, ((blk - mu) / sd).reshape(1, -1).float()], 0)
                ah = ah[-(args.hist - 1):] if args.hist > 1 else ah[:0]
        succ.append(ok)
        dists.append(float(np.linalg.norm(u.get_xy() - goal_xy)))
        tele.append(tp); mind.append(md); land.append(lx)
        if goal_set is not None:
            if ok and i["target_exit"] not in visited_exits:
                raise RuntimeError("teleport-required trial succeeded without reaching the target exit")
            trials.append({**i, "success": ok, "visited_exits": visited_exits, "jump_steps": jump_steps,
                           "steps": steps, "final_dist": dists[-1]})
        print(f"ep {len(succ)} success {ok} final_dist {dists[-1]:.2f} teleported {tp} min_d_tin {md:.2f} land {lx} "
              f"running {np.mean(succ):.3f} tele_rate {np.mean(tele):.3f}", flush=True)
    res = {"run": args.run, "seed": args.seed, "success_rate": float(np.mean(succ)), "success": succ,
           "final_dist": dists, "teleported": tele, "min_d_tin": mind, "land": land,
           "tele_rate": float(np.mean(tele)), "args": vars(args)}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    res["tau"] = tau
    res["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in res["args"].items()}
    if goal_set is not None:
        res["trials"] = trials
        res["right_exit"] = [row["target_exit"] in row["visited_exits"] for row in trials]
        res["right_exit_rate"] = float(np.mean(res["right_exit"]))
    env.close()
    path = out / f"{args.run}_n{args.n}_{args.agg}{args.tag}_{args.seed}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(path)
    print("success_rate", res["success_rate"], "tele_rate", res["tele_rate"],
          "median_min_d_tin", float(np.median(mind)), flush=True)


if __name__ == "__main__":
    main()
