"""Render OGBench pointmaze-teleport-navigate (stochastic teleporters: entering one sends the agent to one of 3
exits uniformly at random) to 64px pixels with vpointmaze's tracking camera, keeping only episodes that contain
at least one teleport. Same cache format as prep_ogbench.py. usage: prep_vpt.py <n_train_eps> <n_val_eps> [workers]"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NAME = "visual-pointmaze-teleport-navigate-v0"
SRC = Path.home() / ".ogbench/data/pointmaze-teleport-navigate-v0"
OUT = Path.home() / f".stable_worldmodel/fmjepa_cache_{NAME}"


def render(job):
    qpos, qvel, row0 = job
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vpointmaze import make_env
    env = make_env("teleport")
    env.reset(seed=0)
    u = env.unwrapped
    mm = np.load(OUT / "pixels.npy", mmap_mode="r+")
    for i in range(len(qpos)):
        u.set_state(qpos[i], qvel[i])
        mm[row0 + i] = u.get_ob().transpose(2, 0, 1)
    mm.flush()
    return len(qpos)


def main():
    ntr, nva = int(sys.argv[1]), int(sys.argv[2])
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for f, ne, v in [(f"{SRC}.npz", ntr, False), (f"{SRC}-val.npz", nva, True)]:
        d = np.load(f)
        ends_all = np.where(d["terminals"])[0]
        st_all = np.r_[0, ends_all[:-1] + 1]
        q = d["qpos"][:, :2]
        jump = np.r_[np.linalg.norm(q[1:] - q[:-1], axis=1) > 2, False]
        keep = [i for i, (a, b) in enumerate(zip(st_all, ends_all)) if jump[a:b].any()][:ne]
        idx = np.concatenate([np.arange(st_all[i], ends_all[i] + 1) for i in keep])
        lens = ends_all[keep] - st_all[keep] + 1
        st = np.r_[0, np.cumsum(lens)[:-1]]
        parts.append(({k: d[k][idx] for k in ("actions", "qpos", "qvel")}, st, st + lens - 1, v))
        print(f, "episodes with teleports kept", len(keep), flush=True)
    N = sum(len(p[0]["qpos"]) for p in parts)
    np.lib.format.open_memmap(OUT / "pixels.npy", mode="w+", dtype=np.uint8, shape=(N, 3, 64, 64)).flush()
    cat = {k: np.concatenate([p[0][k] for p in parts]) for k in ("actions", "qpos", "qvel")}
    offs, lens, split, row = [], [], [], 0
    for m, st, en, v in parts:
        offs.append(st + row); lens.append(en - st + 1); split.append(np.full(len(st), v)); row += len(m["qpos"])
    ch = 5000
    jobs = [(cat["qpos"][i:i + ch], cat["qvel"][i:i + ch], i) for i in range(0, N, ch)]
    done = 0
    with Pool(nw) as pool:
        for k in pool.imap_unordered(render, jobs):
            done += k
            print(f"rendered {done}/{N}", flush=True)
    ep_offset, ep_len = np.concatenate(offs), np.concatenate(lens)
    np.savez(OUT / "meta.npz", action=cat["actions"], qpos=cat["qpos"], qvel=cat["qvel"],
             ep_idx=np.repeat(np.arange(len(ep_len)), ep_len), ep_offset=ep_offset, ep_len=ep_len,
             is_val=np.concatenate(split))
    print("done", OUT, N, flush=True)


if __name__ == "__main__":
    main()
