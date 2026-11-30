"""Push-T planning with a proper H-frame history (the LeWM paper uses 3 for Push-T; our models train on 3-frame windows).
The installed stable-worldmodel eval plans from 1 frame (PlanConfig.history_len is unused, no frame stacking), and
LeWM's rollout takes the first H candidate actions as history actions. Here the history is the last H frames at the
model's time scale (one frame per FS-step action block) plus the action blocks actually executed between them; CEM
candidates only cover the future.

Protocol (LeWM App. D / our eval.py): start = dataset state (episodes of the local Push-T data), goal = dataset frame and
state 25 env steps later, budget 50 env steps, CEM 300 samples x 30 iters, top 30, init var 1, horizon 5 blocks, the
whole plan executed before replanning, cost = ||z_hat_last - z_goal||^2. Success = PushT eval_state (pos err < 20 and
angle err < pi/9) at any step. Also reports the min goal margin (as eval.py's min_margin).
The first history is the dataset frames/actions before the start (starts need >= (H-1)*FS earlier steps).

usage: plan_pusht.py <run> [--hist 3] [--K_pred N] [--episodes 50] [--seed 42] [--tag x]"""
import argparse
import os
import json
import numpy as np
import torch
import torch.nn.functional as Fn
import gymnasium as gym
import stable_worldmodel  # noqa: F401
from lewm_fm import CKPT
from plan_ogb import load_planner
from train import CACHE, FS, RUNS, angular_error, to_img

GOAL, BUDGET, HZN = 25, 50, 5


def margin(st, gs):
    pos = np.linalg.norm(gs[:4] - st[:4])
    ang = angular_error(st[4], gs[4])
    return max(pos / 20.0, ang / (np.pi / 9)), (pos < 20 and ang < np.pi / 9)


def render112(u):
    fr = torch.from_numpy(np.ascontiguousarray(u.render())).permute(2, 0, 1)[None].float()
    return Fn.interpolate(fr, size=(112, 112), mode="bilinear", antialias=True).round().clamp(0, 255).to(torch.uint8)


@torch.no_grad()
def rollout_cost(model, zh, ah, cand, zg, H):
    """zh (Hh, D) history latents, ah (Hh-1, A10) executed action blocks between them, cand (S, HZN, A10) future blocks.
    Prediction i uses the last <= H latents and their action blocks (the newest latent's block = the candidate's)."""
    S = cand.shape[0]
    emb = zh[None].expand(S, -1, -1)
    acts = torch.cat([ah[None].expand(S, -1, -1), cand], 1) if len(ah) else cand  # (S, Hh-1+HZN, A10)
    n0 = zh.shape[0]
    for i in range(HZN):
        T = emb.shape[1]
        a_win = acts[:, T - min(T, H):T]  # blocks aligned with the latents in the window
        e_win = emb[:, -min(T, H):]
        with torch.autocast(emb.device.type, dtype=torch.bfloat16, enabled=emb.is_cuda):
            nxt = model.predict(e_win, model.action_encoder(a_win)).float()[:, -1:]
        emb = torch.cat([emb, nxt], 1)
    return (emb[:, -1] - zg).pow(2).sum(-1), emb[:, n0:]


def cem(model, zh, ah, zg, H, lo, hi, gen, S=300, iters=30, topk=30, *, return_pool=False):
    A = lo.numel()
    mean = torch.zeros(HZN, A, device=zh.device)
    std = torch.ones(HZN, A, device=zh.device)
    for _ in range(iters):
        c = torch.randn(S, HZN, A, device=zh.device, generator=gen) * std + mean
        c[0] = mean
        c = torch.maximum(torch.minimum(c, hi), lo)
        cost, _ = rollout_cost(model, zh, ah, c, zg, H)
        el = c[torch.topk(cost, topk, largest=False).indices]
        mean, std = el.mean(0), el.std(0)
    if return_pool:
        # The new elite mean is the selected plan. It need not occur in this pool.
        return mean, c, cost
    return mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--hist", type=int, default=3)
    ap.add_argument("--K_pred", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cem_samples", type=int, default=300)  # CEM candidates per iteration (LeWM protocol: 300)
    ap.add_argument("--split", default="heldout", choices=["heldout", "all"],
                    help="heldout: start/goal episodes only from the 50 episodes excluded from model training "
                         "(train.Data split, seed 0); all: the pre-26-Nov protocol (all 500 episodes)")
    args = ap.parse_args()
    dev = "cuda"
    ck = torch.load(CKPT / f"{args.run}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    if os.environ.get("DETERMINISTIC"):  # reproducibility check: deterministic CUDA kernels (needs CUBLAS_WORKSPACE_CONFIG)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model, data = load_planner(ck, args.K_pred, args.seed, dev)
    model = model.to(dev).eval()
    H = a["H"]
    meta = np.load(CACHE / "meta.npz")
    act_raw = np.nan_to_num(meta["action"].astype(np.float32))
    mu, sd = act_raw.mean(0), act_raw.std(0) + 1e-6
    lo = torch.tensor(np.tile((-1 - mu) / sd, FS), device=dev, dtype=torch.float32)
    hi = torch.tensor(np.tile((1 - mu) / sd, FS), device=dev, dtype=torch.float32)
    st_all = np.concatenate([meta["pos_agent"], meta["block_pose"], meta["vel_agent"]], 1).astype(np.float64)
    off, ln = meta["ep_offset"], meta["ep_len"]
    env = gym.make("swm/PushT-v1")
    env.reset(seed=args.seed)
    u = env.unwrapped
    rng = np.random.RandomState(args.seed)  # used only to draw start states, so starts are shared across models
    eps = np.random.RandomState(0).permutation(len(off))[:50] if args.split == "heldout" else np.arange(len(off))
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    enc = lambda pix_u8: model.encode({"pixels": to_img(pix_u8, dev)[:, None]})["emb"][:, 0].float()
    pre = (args.hist - 1) * FS
    succ, mins, starts, succ_pos = [], [], [], []
    while len(succ) < args.episodes:
        e = int(eps[rng.randint(len(eps))])
        o, L = int(off[e]), int(ln[e])
        if L - GOAL - 1 - pre <= 0:
            continue
        t = o + pre + rng.randint(0, L - GOAL - 1 - pre)
        gs = st_all[t + GOAL]
        if margin(st_all[t], gs)[1]:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zg = enc(torch.from_numpy(np.ascontiguousarray(data.pix[t + GOAL:t + GOAL + 1])))[0]
            hidx = [t - FS * k for k in range(args.hist - 1, -1, -1)]
            zh = enc(torch.from_numpy(np.stack([np.asarray(data.pix[i]) for i in hidx])))
        ah = torch.from_numpy(np.stack([((act_raw[i:i + FS] - mu) / sd).reshape(-1) for i in hidx[:-1]])).to(dev).float() \
            if args.hist > 1 else torch.zeros(0, FS * 2, device=dev)
        u.block.velocity, u.block.angular_velocity = (0, 0), 0  # _set_state does not reset the block's motion
        u._set_state(st_all[t])
        ok, best, steps, okp = False, np.inf, 0, False
        while steps < BUDGET and not ok:
            plan = cem(model, zh, ah, zg, H, lo, hi, gen, S=args.cem_samples)
            for b in range(HZN):
                blk = (plan[b].view(FS, 2).cpu().numpy() * sd + mu).clip(-1, 1)
                for a_ in blk:
                    obs, *_ = env.step(a_)
                    steps += 1
                    mg, s_ = margin(obs["state"], gs)
                    best = min(best, mg)
                    okp |= bool(np.linalg.norm(gs[:4] - obs["state"][:4]) < 20.0)  # position-only criterion (angle ignored)
                    if s_:
                        ok = True
                    if ok or steps >= BUDGET:
                        break
                if ok or steps >= BUDGET:
                    break
                # new history: append this block's end frame and the executed block, keep the last args.hist
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zn = enc(render112(u))
                zh = torch.cat([zh, zn], 0)[-args.hist:]
                ah = torch.cat([ah, ((torch.from_numpy(blk) - torch.from_numpy(mu)) / torch.from_numpy(sd)).reshape(1, -1).to(dev).float()], 0)
                ah = ah[-(args.hist - 1):] if args.hist > 1 else ah[:0]
        succ.append(ok)
        succ_pos.append(okp or ok)
        starts.append([e, int(t)])
        mins.append(best)
        print(f"ep {len(succ)} success {ok} min_margin {best:.2f} running {np.mean(succ):.3f}", flush=True)
    res = {"run": args.run, "hist": args.hist, "seed": args.seed, "angle_error": "circular", "split": args.split,
           "cem_samples": args.cem_samples, "K_pred": args.K_pred, "starts": starts,
           "success_rate": float(np.mean(succ)),
           "min_margin_mean": float(np.mean(np.minimum(mins, 5.0))), "min_margin_median": float(np.median(mins)),
           "success": succ, "min_margin": mins,
           "success_pos_rate": float(np.mean(succ_pos)), "success_pos": succ_pos}
    out = RUNS / ("plan_pusht_heldout" if args.split == "heldout" else "plan_pusht")  # pre-fix outputs stay separate
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.run}_h{args.hist}{args.tag}_{args.seed}.json").write_text(json.dumps(res))
    print(f"success_rate {res['success_rate']:.3f} min_margin_mean {res['min_margin_mean']:.3f} median {res['min_margin_median']:.3f}", flush=True)


if __name__ == "__main__":
    main()
