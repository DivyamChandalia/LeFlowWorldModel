"""Goal-conditioned CEM planning on OGBench visual-antmaze with a lewm_fm checkpoint.

Protocol (LeWM's Push-T eval, as used by EpicWorldModel on OGBench): start from a held-out (val) dataset state,
goal = the dataset frame `goal_offset` env steps later, budget `budget` env steps, CEM (300 samples, 30 iters,
top-30, unit initial variance, mean kept as candidate 0 -- stable_worldmodel's CEMSolver) over `horizon` chunks
of FS actions, receding horizon = full plan. Cost = LeWM's get_cost (squared latent distance to the goal at the
last predicted step). Success = agent xy within OGBench's goal tolerance (0.5) of the goal xy at any step.
Starts whose goal is already within tolerance are skipped.

usage: plan_ogb.py <run> [--episodes 50] [--seed 0] [--K_pred 4]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import ogbench  # noqa: E402,F401
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from lewm_fm import CKPT, LeWMFM, make_data, recalib_bn  # noqa: E402
from plan_lewm import LeWMFMPlan  # noqa: E402
from train import FS, MEAN, STD  # noqa: E402


def to_in(frames, dev, size=112):  # (N, 64, 64, 3) uint8 -> normalized (N, 3, size, size)
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(dev).permute(0, 3, 1, 2).float()
    x = (x - MEAN.to(dev)) / STD.to(dev)
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def load_planner(ck, K_pred, seed, dev):
    """LeWM-arch checkpoint (lewm_fm.py) -> LeWMFMPlan; shared-flow-net checkpoint (train.py) -> FMJEPAPlan."""
    a = ck["args"]
    if "depth_enc" in a:  # train.py / model.py FMJEPA: predictor = encoder flow net + action layers
        from ogb_data import OGBData, NAMES
        from plan_model import FMJEPAPlan
        data = OGBData(a["H"], NAMES[a["data"]])
        mk = dict(P=a["P"], depth_enc=a["depth_enc"], depth_pred=a["depth_pred"], head=a["head"],
                  gate_init=a["gate_init"], H=a["H"], W=a["W"], heads=a["heads"], patch=a["patch"],
                  head_hidden=a["head_hidden"], seq=a.get("seq", False))
        model = FMJEPAPlan(mk, z_norm=a["z_norm"], K_enc=a["K_enc"], K_pred=K_pred or 4, H=a["H"],
                           pred_resid=a["pred_resid"], det=a["det"], enc_noise=a["enc_noise"], seed=seed)
        model.m.load_state_dict(ck["model"])
        model.K_pred = K_pred or 4
        return model, data
    data = make_data(a.get("data", "pusht"), a["H"])
    base = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=a["K_pred"], A=getattr(data, "A", 2),
                  head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4))
    base.load_state_dict(ck["model"])
    base.enc_zero = a.get("enc_zero", False)
    recalib_bn(base.to(dev), data, dev)  # precise BN with the final weights
    model = LeWMFMPlan(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=K_pred or a["K_pred"],
                       A=getattr(data, "A", 2), seed=seed, head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False), enc_zero=a.get("enc_zero", False), pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4))
    model.load_state_dict(base.state_dict())
    model.act_ada = bool(a.get("seq_act_ada", False))
    return model, data


@torch.no_grad()
def cem(model, info, A, horizon, gen, S=300, iters=30, topk=30, lo=None, hi=None):
    """lo/hi: (A,) bounds of the executable action box in normalized units; candidates are clamped to it so the
    model scores exactly the actions the env will execute (else CEM exploits clipped, never-seen actions)."""
    dev = info["pixels"].device
    mean = torch.zeros(1, horizon, A, device=dev)
    std = torch.ones(1, horizon, A, device=dev)
    for _ in range(iters):
        c = torch.randn(1, S, horizon, A, device=dev, generator=gen) * std[:, None] + mean[:, None]
        c[:, 0] = mean
        if lo is not None:
            c = torch.maximum(torch.minimum(c, hi), lo)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cost = model.get_cost(dict(info), c).float()
        idx = torch.topk(cost, topk, dim=1, largest=False).indices[0]
        el = c[0, idx]
        mean, std = el.mean(0, keepdim=True), el.std(0, keepdim=True)
    return mean[0]  # (horizon, A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--anchor", default="random", choices=["random", "teleport"],
                    help="teleport: each episode starts 10-25 steps before a val-set teleport event and the goal is "
                         "the dataset frame 10-25 steps after it (route crosses a random-exit teleporter)")
    ap.add_argument("--ep_start", type=int, default=0, help="run episodes [ep_start, ep_start+episodes) of the "
                    "seed's episode sequence (earlier ones are sampled and skipped), for chunked runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal_offset", type=int, default=25)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=5)  # chunks of FS env steps
    ap.add_argument("--K_pred", type=int, default=None)
    ap.add_argument("--no_clamp", action="store_true")
    ap.add_argument("--cem_samples", type=int, default=300, help="CEM candidates (compute-matched LeWM: 300*N)")
    ap.add_argument("--n_samples", type=int, default=1, help="EpicWM planning: noise draws per candidate")
    ap.add_argument("--beta", type=float, default=0.0, help="EpicWM exploration weight (z-scored variance)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cost_mode", default="last", help="last | min | mean | prob (success probability over n_samples)")
    ap.add_argument("--replan", type=int, default=0, help="execute this many FS-chunks before replanning (0 = full plan)")
    args = ap.parse_args()
    dev = "cuda"
    ck = torch.load(CKPT / f"{args.run}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    model, data = load_planner(ck, args.K_pred or a.get("K_pred", 4), args.seed, dev)
    model = model.to(dev).eval()
    if hasattr(model, "n_samples"):
        model.n_samples, model.beta = args.n_samples, args.beta
    if hasattr(model, "cost_mode"):
        model.cost_mode = args.cost_mode
    mu = torch.tensor(data.act_mu, device=dev)
    sd = torch.tensor(data.act_sd, device=dev)
    lo, hi = ((-1 - mu) / sd).repeat(FS), ((1 - mu) / sd).repeat(FS)
    if args.no_clamp:
        lo = hi = None

    if a["data"] in ("pointmaze", "teleport"):
        from vpointmaze import make_env
        env = make_env("teleport" if a["data"] == "teleport" else "giant")
    else:
        env = gym.make("visual-antmaze-giant-v0")
    env.reset(seed=args.seed, options={"task_id": 1})
    u = env.unwrapped
    tol = u._goal_tol
    rng = np.random.RandomState(args.seed)
    val_eps = np.where(data.is_val)[0]
    if args.cost_mode == "prob":  # calibrate the latent goal tolerance: frame pairs 1-3 steps apart, xy within tol
        crng = np.random.RandomState(123)
        tr = np.where(~data.is_val)[0]
        A_, B_ = [], []
        while len(A_) < 512:
            e = crng.choice(tr)
            o, L = int(data.ep_offset[e]), int(data.ep_len[e])
            i = o + crng.randint(0, L - 4)
            j = i + crng.randint(1, 4)
            if np.linalg.norm(data.qpos[i, :2] - data.qpos[j, :2]) <= tol:
                A_.append(i); B_.append(j)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            enc = lambda ids: torch.cat([model.encode({"pixels": to_in(np.asarray(data.pix[ids[k:k + 64]]).transpose(0, 2, 3, 1), dev)[:, None]})["emb"][:, 0].float()
                                         for k in range(0, len(ids), 64)])
            dd = (enc(A_) - enc(B_)).pow(2).sum(-1)
        model.tau = float(dd.median())
        print(f"latent goal tolerance tau = {model.tau:.3f} (median sq. dist. of within-tol pairs)", flush=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    succ, dists = [], []
    if args.anchor == "teleport":  # teleport events (i -> i+1 jump) inside val episodes, with room on both sides
        q2 = data.qpos[:, :2]
        jump = np.r_[np.linalg.norm(q2[1:] - q2[:-1], axis=1) > 2, False]
        events = [i for e in val_eps for i in range(int(data.ep_offset[e]) + 25, int(data.ep_offset[e] + data.ep_len[e]) - 26)
                  if jump[i]]
        events = [events[k] for k in rng.permutation(len(events))]
        print("teleport events in val:", len(events), flush=True)
    n_seen = k_ev = 0
    while len(succ) < args.episodes:
        if args.anchor == "teleport":
            if k_ev >= len(events) * 2:
                break
            i = events[k_ev % len(events)]
            k_ev += 1
            t, g = i - rng.randint(10, 26), i + 1 + rng.randint(10, 26)
        else:
            e = rng.choice(val_eps)
            o, L = int(data.ep_offset[e]), int(data.ep_len[e])
            t = o + rng.randint(0, L - args.goal_offset)
            g = t + args.goal_offset
        goal_xy = data.qpos[g, :2]
        if np.linalg.norm(data.qpos[t, :2] - goal_xy) <= tol:
            continue
        n_seen += 1
        if n_seen <= args.ep_start:  # same episode sequence as an unchunked run; skip the earlier ones
            continue
        u.set_state(data.qpos[t], data.qvel[t])
        goal_img = to_in(np.asarray(data.pix[g]).transpose(1, 2, 0)[None], dev)
        ok, steps = False, 0
        while steps < args.budget and not ok:
            obs = to_in(u.get_ob()[None], dev)
            info = {"pixels": obs[:, None, None].expand(1, 1, 1, *obs.shape[1:]),
                    "goal": goal_img[:, None, None].expand(1, 1, 1, *goal_img.shape[1:])}
            plan = cem(model, info, FS * data.A, args.horizon, gen, S=args.cem_samples, lo=lo, hi=hi)
            acts = (plan.view(-1, FS, data.A) * sd + mu).clamp(-1, 1).reshape(-1, data.A).cpu().numpy()
            if args.replan:
                acts = acts[:FS * args.replan]
            for act in acts:
                u.step(act)
                steps += 1
                if np.linalg.norm(u.get_xy() - goal_xy) <= tol:
                    ok = True
                    break
                if steps >= args.budget:
                    break
        succ.append(ok)
        dists.append(float(np.linalg.norm(u.get_xy() - goal_xy)))
        print(f"ep {len(succ)} success {ok} final_dist {dists[-1]:.2f} running {np.mean(succ):.3f}", flush=True)
    res = {"run": args.run, "seed": args.seed, "success_rate": float(np.mean(succ)), "success": succ,
           "final_dist": dists, "args": vars(args)}
    out = ROOT / "runs/plan_ogb"
    out.mkdir(parents=True, exist_ok=True)
    fname = (f"{args.run}_K{args.K_pred or a.get('K_pred', 4)}{args.tag}_{args.seed}"
             + (f"_from{args.ep_start}" if args.ep_start else "") + ".json")
    (out / fname).write_text(json.dumps(res))
    print("success_rate", res["success_rate"], flush=True)


if __name__ == "__main__":
    main()
