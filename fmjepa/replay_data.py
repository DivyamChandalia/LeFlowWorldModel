"""Model-free dataset-action replay success for the endpoint analysis (Fig. exploit): exactly the starts that
diag_pexploit.py draws for planning seed SEED (start selection depends only on the seed), but each replay runs in a
FRESHLY reset simulator, so the result cannot depend on a preceding model rollout. CPU only.
usage: replay_data.py <seed> [<seed> ...]   (N=50 trials per seed, held-out split)"""
import os, sys
import numpy as np
import gymnasium as gym
import stable_worldmodel  # noqa: F401
from plan_pusht import GOAL, HZN, margin
from train import CACHE, FS

meta = np.load(CACHE / "meta.npz")
act_raw = np.nan_to_num(meta["action"].astype(np.float32))
st_all = np.concatenate([meta["pos_agent"], meta["block_pose"], meta["vel_agent"]], 1).astype(np.float64)
off, ln = meta["ep_offset"], meta["ep_len"]
eps = np.random.RandomState(0).permutation(len(off))[:50]
pre, n_ep = 2 * FS, int(os.environ.get("N", 50))
env = gym.make("swm/PushT-v1")
tot = []
for seed in map(int, sys.argv[1:]):
    rng = np.random.RandomState(seed)
    succ = []
    while len(succ) < n_ep:
        e = int(eps[rng.randint(len(eps))])
        o, L = int(off[e]), int(ln[e])
        if L - GOAL - 1 - pre <= 0:
            continue
        t = o + pre + rng.randint(0, L - GOAL - 1 - pre)
        gs = st_all[t + GOAL]
        if margin(st_all[t], gs)[1]:
            continue
        env.reset(seed=seed); u = env.unwrapped
        u.block.velocity, u.block.angular_velocity = (0, 0), 0
        u._set_state(st_all[t])
        best = np.inf
        for a_ in act_raw[t:t + FS * HZN].clip(-1, 1):
            obs, *_ = env.step(a_)
            best = min(best, margin(obs["state"], gs)[0])
        succ.append(best < 1)
    print(f"REPLAY seed {seed}: dataset-action open-loop success {np.mean(succ) * 100:.1f}% (n={len(succ)})", flush=True)
    tot += succ
print(f"REPLAY all: {np.mean(tot) * 100:.1f}% (n={len(tot)})", flush=True)
