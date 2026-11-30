"""One-off: convert PushT h5 pixels (224px) to a 112px uint8 memmap + small metadata npz.

Output (~1.9 GB) is shared by all runs through the OS page cache, so concurrent
runs do not each hold a copy in RAM.
"""
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (blosc filter for pixels)
import numpy as np
import torch
import torch.nn.functional as F

SRC = Path.home() / ".stable_worldmodel/pusht_expert_train.h5"
OUT = Path.home() / ".stable_worldmodel/fmjepa_cache"
RES = int(sys.argv[1]) if len(sys.argv) > 1 else 112


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = h5py.File(SRC, "r")
    N = f["pixels"].shape[0]
    mm = np.lib.format.open_memmap(OUT / f"pixels_{RES}.npy", mode="w+", dtype=np.uint8,
                                   shape=(N, 3, RES, RES))
    chunk = 500
    for i in range(0, N, chunk):
        x = torch.from_numpy(f["pixels"][i:i + chunk]).cuda().permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
        mm[i:i + chunk] = x.round().clamp(0, 255).byte().cpu().numpy()
        if i % 10000 == 0:
            print(i, N, flush=True)
    mm.flush()
    np.savez(
        OUT / "meta.npz",
        action=f["action"][:],
        ep_idx=f["ep_idx"][:],
        ep_len=f["ep_len"][:],
        ep_offset=f["ep_offset"][:],
        pos_agent=f["pos_agent"][:],
        block_pose=f["block_pose"][:],
        vel_agent=f["vel_agent"][:],
    )
    print("done")


if __name__ == "__main__":
    main()
