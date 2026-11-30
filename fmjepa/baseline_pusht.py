"""Trivial Push-T baselines on the paper's planning protocol (reviewer request): same held-out starts as plan_pusht.py
for planning seeds 42-45 (start selection depends only on the seed), 50-step budget, success = margin<1 at any step.
Policies: do-nothing (zero relative action) and uniform-random actions in [-1,1]. Also reports position-only success
(position criterion only, angle ignored). CPU only."""
import sys
import numpy as np
import gymnasium as gym
import stable_worldmodel  # noqa: F401
from plan_pusht import GOAL, margin
from train import CACHE, FS, angular_error

BUDGET = 50
meta = np.load(CACHE / "meta.npz")
st_all = np.concatenate([meta["pos_agent"], meta["block_pose"], meta["vel_agent"]], 1).astype(np.float64)
off, ln = meta["ep_offset"], meta["ep_len"]
eps = np.random.RandomState(0).permutation(len(off))[:50]
pre = 2 * FS
env = gym.make("swm/PushT-v1")
res = {}
for seed in (42, 43, 44, 45):
    rng = np.random.RandomState(seed); starts = []
    while len(starts) < 50:
        e = int(eps[rng.randint(len(eps))]); o, L = int(off[e]), int(ln[e])
        if L - GOAL - 1 - pre <= 0: continue
        t = o + pre + rng.randint(0, L - GOAL - 1 - pre); gs = st_all[t + GOAL]
        if margin(st_all[t], gs)[1]: continue
        starts.append(t)
    for pol in ("do-nothing", "random"):
        arng = np.random.RandomState(1000 + seed)
        full = pos = 0
        for t in starts:
            gs = st_all[t + GOAL]
            env.reset(seed=seed); u = env.unwrapped
            u.block.velocity, u.block.angular_velocity = (0, 0), 0; u._set_state(st_all[t])
            ok = okp = False
            for _ in range(BUDGET):
                a = np.zeros(2, np.float32) if pol == "do-nothing" else arng.uniform(-1, 1, 2).astype(np.float32)
                obs, *_ = env.step(a); s = obs["state"]
                ok |= margin(s, gs)[1]; okp |= np.linalg.norm(gs[:4] - s[:4]) < 20.0
            full += ok; pos += okp
        res.setdefault(pol, []).append((full / 50, pos / 50))
for pol, v in res.items():
    v = np.array(v) * 100
    print(f"BASELINE {pol:10s} full success per seed {v[:, 0].round(0)} mean {v[:, 0].mean():.1f}% | position-only per seed {v[:, 1].round(0)} mean {v[:, 1].mean():.1f}%")
