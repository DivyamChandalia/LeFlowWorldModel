"""Collect the Push-T training data with stable-worldmodel 0.1.1's own collection policy (WeakPolicy: random actions
sampled near the block), 224 px, 100 environment steps per episode (101 frames), HDF5 output, as used by the paper
(500 episodes). usage: collect_pusht.py [n_episodes] [out.h5] [seed]
Note: the paper's file was collected the same way with an unrecorded seed (SHA-256 in the README), so a re-collected
file differs sample-wise from it."""
import sys
from pathlib import Path

import stable_worldmodel as swm
from stable_worldmodel.envs.pusht import WeakPolicy

n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / ".stable_worldmodel/pusht_expert_train.h5"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
STEPS = 101  # frames per episode in the paper's file (ep_len 101)
world = swm.World("swm/PushT-v1", num_envs=1, image_shape=(224, 224), max_episode_steps=STEPS)
world.set_policy(WeakPolicy(seed=seed))
world.collect(path=out, episodes=n, seed=seed, format="hdf5")
import h5py, numpy as np  # noqa: E402  add the per-step episode index the caches read (as in the paper's file)
with h5py.File(out, "a") as f:
    if "ep_idx" not in f:
        f["ep_idx"] = np.repeat(np.arange(len(f["ep_len"]), dtype=np.int32), f["ep_len"][:])
print("wrote", out)
