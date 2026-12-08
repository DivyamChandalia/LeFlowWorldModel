"""Render the decision-rate teleport data (fmjepa/gen_teleport_ar5.py: action repeat 5, one stored row per decision)
to stable-worldmodel HDF5, with the same renderer, camera, resolution and file layout as fmjepa/render_teleport_h5.py
(its render() worker is reused unchanged), so the frames look exactly like the current teleport data.

Differences from pointmaze_teleport_{train,val}.h5: one row = one decision = 5 env steps (frameskip 5 done in the data;
train with frameskip 1 over rows); action is (N, 10) = the held 2-d action for each of the 5 steps (identical), so the
model's action input keeps its size (5 x 2); teleport / exit_idx come from the generator (exact, per row: a jump during
the row's 5 steps); trapped = row inside the sealed (1,7) cell. attrs: action_repeat = 5, env_steps_per_row = 5.
Output: $STABLEWM_HOME/datasets/pointmaze_teleport_ar5_{train,val}.h5 (+ pointmaze_teleport_ar5_counts.json)
usage: render_teleport_ar5_h5.py [--workers N] [--res 64]   (env: STABLEWM_HOME, OGBENCH_DIR_AR5)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import render_teleport_h5 as rt  # noqa: E402  (render worker, cell(), EXIT_IJ, SEALED_IJ, SHADOWSIZE, MAX_HOURS)

SRC = Path(os.environ.get("OGBENCH_DIR_AR5", Path.home() / ".ogbench/data_ar5"))
OUT = Path(os.environ.get("STABLEWM_HOME", Path.home() / ".stable_worldmodel")) / "datasets"
SOURCES = {"train": ["pointmaze-teleport-ar5-navigate-v0.npz", "pointmaze-teleport-ar5-stitch-v0.npz"],
           "val": ["pointmaze-teleport-ar5-navigate-v0-val.npz", "pointmaze-teleport-ar5-stitch-v0-val.npz"]}
MIN_TELEPORTS = 10000


def load(name):
    d = dict(np.load(SRC / name))
    ends = np.flatnonzero(d["terminals"])
    starts = np.r_[0, ends[:-1] + 1]
    return d, starts, ends - starts + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=500)
    args = ap.parse_args()
    t0 = time.time()
    splits, report = {}, {}
    for split, names in SOURCES.items():
        parts = [load(n) for n in names]
        for n, (d, s, l) in zip(names, parts):
            tele = d["teleport"].astype(bool)
            i, j = rt.cell(d["qpos"][:, :2])
            report[n] = {"episodes": int(len(l)), "rows": int(len(tele)), "teleports": int(tele.sum()),
                         "exits": np.bincount(d["exit_idx"][tele], minlength=3).tolist(),
                         "trapped_rows": int(((i == rt.SEALED_IJ[0]) & (j == rt.SEALED_IJ[1])).sum()),
                         "episodes_with_teleport": int(sum(tele[a:a + b].any() for a, b in zip(s, l)))}
            print(n, json.dumps(report[n]), flush=True)
        splits[split] = parts
    n_train = sum(report[n]["teleports"] for n in SOURCES["train"])
    print(f"TRAIN teleports {n_train} (expected >= {MIN_TELEPORTS})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pointmaze_teleport_ar5_counts.json").write_text(json.dumps(report, indent=1))
    if n_train < MIN_TELEPORTS:
        print("STOP: fewer teleports than expected; not rendering", flush=True)
        sys.exit(3)

    import h5py
    import hdf5plugin
    total_rows = sum(len(p[0]["qpos"]) for s in splits.values() for p in s)
    for split, parts in splits.items():
        qpos = np.concatenate([p[0]["qpos"] for p in parts]).astype(np.float64)
        qvel = np.concatenate([p[0]["qvel"] for p in parts]).astype(np.float64)
        act = np.concatenate([p[0]["actions"] for p in parts]).astype(np.float32)
        tele = np.concatenate([p[0]["teleport"] for p in parts]).astype(np.uint8)
        ex = np.concatenate([p[0]["exit_idx"] for p in parts]).astype(np.int8)
        lens = np.concatenate([p[2] for p in parts])
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        N, E = len(qpos), len(lens)
        i, j = rt.cell(qpos[:, :2])
        trap = ((i == rt.SEALED_IJ[0]) & (j == rt.SEALED_IJ[1])).astype(np.uint8)
        path = OUT / f"pointmaze_teleport_ar5_{split}.h5"
        tmp = path.with_suffix(".h5.tmp")
        with h5py.File(tmp, "w") as f:
            P = f.create_dataset("pixels", (N, args.res, args.res, 3), np.uint8, chunks=(1, args.res, args.res, 3),
                                 **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
            st = np.concatenate([qpos[:, :2], qvel[:, :2]], 1).astype(np.float32)
            f.create_dataset("action", data=act, chunks=(1000, act.shape[1]))
            f.create_dataset("state", data=st, chunks=(1000, 4))
            f.create_dataset("proprio", data=st, chunks=(1000, 4))
            f.create_dataset("episode_idx", data=np.repeat(np.arange(E, dtype=np.int64), lens), chunks=(1000,))
            f.create_dataset("step_idx", data=np.concatenate([np.arange(l, dtype=np.int64) for l in lens]), chunks=(1000,))
            f.create_dataset("ep_len", data=lens.astype(np.int32))
            f.create_dataset("ep_offset", data=starts.astype(np.int64))
            f.create_dataset("teleport", data=tele, chunks=(1000,))
            f.create_dataset("exit_idx", data=ex, chunks=(1000,))
            f.create_dataset("trapped", data=trap, chunks=(1000,))
            f.attrs["source"] = json.dumps(SOURCES[split])
            f.attrs["generator"] = "fmjepa/gen_teleport_ar5.py + fmjepa/render_teleport_ar5_h5.py"
            f.attrs["action_repeat"] = 5
            f.attrs["env_steps_per_row"] = 5
            f.attrs["exit_ij"] = json.dumps(rt.EXIT_IJ)
            f.attrs["render"] = json.dumps({"res": args.res, "camera": "vpointmaze 'back' (agent-tracking)",
                                            "backend": os.environ.get("MUJOCO_GL"), "shadowsize": rt.SHADOWSIZE})
            jobs = [(qpos[a:a + args.chunk], qvel[a:a + args.chunk], args.res) for a in range(0, N, args.chunk)]
            done, t_split = 0, time.time()
            with Pool(args.workers) as pool:
                for k, frames in enumerate(pool.imap(rt.render, jobs)):
                    P[k * args.chunk:k * args.chunk + len(frames)] = frames
                    done += len(frames)
                    el = time.time() - t_split
                    if k == 2 * args.workers and split == "train":  # speed guard after the warm-up chunks
                        total_h = el / done * total_rows / 3600
                        print(f"speed: {done / el:.0f} frames/s, projected total {total_h:.2f} h", flush=True)
                        if total_h > rt.MAX_HOURS:
                            print(f"STOP: projected render time {total_h:.1f} h > {rt.MAX_HOURS} h", flush=True)
                            sys.exit(6)
                    if k % 100 == 0 or done == N:
                        print(f"{split}: rendered {done}/{N}  {el / 60:.1f} min", flush=True)
        os.replace(tmp, path)
        print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB), {E} episodes, {N} rows", flush=True)

    with h5py.File(OUT / "pointmaze_teleport_ar5_train.h5", "r") as f:
        idx = np.sort(np.random.default_rng(0).choice(f["pixels"].shape[0], 200, replace=False))
        fr = np.stack([f["pixels"][int(a)] for a in idx]).astype(np.float32)
        print(f"frame check: mean {fr.mean():.1f} std {fr.std():.1f} per-frame-std min {fr.std((1, 2, 3)).min():.1f} "
              f"distinct {len({fr[a].tobytes() for a in range(len(fr))})}/200", flush=True)
        assert fr.std((1, 2, 3)).min() > 1.0 and fr.std() > 5.0
        a = f["action"][:20000]
        print(f"action check: shape {f['action'].shape}, 5 per-step actions identical in "
              f"{np.mean(np.all(np.isclose(a.reshape(len(a), 5, -1), a[:, None, :2]), axis=(1, 2))):.3f} of rows", flush=True)
    import stable_worldmodel as swm
    ds = swm.data.load_dataset("pointmaze_teleport_ar5_train.h5", num_steps=4, frameskip=1,
                               keys_to_load=["pixels", "action", "proprio", "state"],
                               keys_to_cache=["action", "proprio", "state"])
    item = ds[len(ds) // 2]
    print("swm load_dataset OK:", len(ds), "windows;", {k: tuple(v.shape) for k, v in item.items()}, flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
