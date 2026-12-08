"""OGBench pointmaze-teleport (navigate + stitch) rendered to 64 px pixels, written as stable-worldmodel HDF5 files.

TRAIN = pointmaze-teleport-{navigate,stitch}-v0.npz, VAL = their -val.npz (OGBench's own data: noisy-expert navigation
and short goal-reaching stitch trajectories). Frames are rendered from the recorded qpos/qvel with fmjepa/vpointmaze.py's
agent-tracking 'back' camera (the paper's visual point maze), as fmjepa/prep_vpt.py did.

Step 1 counts, per dataset: teleport events (a jump > 2 units between consecutive qpos inside an episode), which exit was
landed on (0 = (1,7), the sealed dead-end; 1 = (6,1); 2 = (6,10), OGBench's teleport_out_ijs order) and rows spent inside
the sealed exit. If TRAIN holds fewer than MIN_TELEPORTS events the script stops before rendering (fallback: own generator).

Output in $STABLEWM_HOME/datasets/: pointmaze_teleport_{train,val}.h5 with the official pusht_expert_train.h5 layout:
pixels (N,64,64,3) uint8 (one frame per chunk, Blosc lz4 level 5, byte shuffle), action (N,2), state (N,4) = [x, y, vx, vy],
proprio (N,4) = state, episode_idx / step_idx (N,), ep_len / ep_offset (per episode), plus teleport (N,) uint8 (1 if the
step t -> t+1 jumps), exit_idx (N,) int8 (exit landed at t+1, -1 otherwise) and trapped (N,) uint8 (row inside (1,7)).
usage: render_teleport_h5.py [--workers N] [--res 64]   (env: STABLEWM_HOME, OGBENCH_DIR)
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
OGB = Path(os.environ.get("OGBENCH_DIR", Path.home() / ".ogbench/data"))
OUT = Path(os.environ.get("STABLEWM_HOME", Path.home() / ".stable_worldmodel")) / "datasets"
SOURCES = {"train": ["pointmaze-teleport-navigate-v0.npz", "pointmaze-teleport-stitch-v0.npz"],
           "val": ["pointmaze-teleport-navigate-v0-val.npz", "pointmaze-teleport-stitch-v0-val.npz"]}
# OGBench teleport maze (ogbench/locomaze/maze.py): maze_unit 4, offsets (4, 4); ij -> xy: x = 4j - 4, y = 4i - 4
EXIT_IJ = [(1, 7), (6, 1), (6, 10)]
EXIT_XY = np.array([[4 * j - 4, 4 * i - 4] for i, j in EXIT_IJ], dtype=np.float64)
SEALED_IJ = (1, 7)
MIN_TELEPORTS = 2000
SHADOWSIZE = int(os.environ.get("RENDER_SHADOWSIZE", 512))  # recorded in the h5 attrs; evaluation renders must match
MAX_HOURS = float(os.environ.get("RENDER_MAX_HOURS", 3.0))  # stop early if the projected render time is longer


def cell(xy):  # OGBench xy_to_ij for the teleport maze, vectorised
    return ((xy[:, 1] + 4 + 2) // 4).astype(int), ((xy[:, 0] + 4 + 2) // 4).astype(int)


def load(name):
    d = np.load(OGB / name)
    ends = np.flatnonzero(d["terminals"])
    starts = np.r_[0, ends[:-1] + 1]
    return {k: d[k] for k in ("actions", "qpos", "qvel")}, starts, ends - starts + 1


def annotate(qpos, starts, lens):
    """Per-row teleport flag, exit index and trapped flag (all within episodes)."""
    N = len(qpos)
    step = np.r_[np.linalg.norm(qpos[1:, :2] - qpos[:-1, :2], axis=1), 0.0]
    last = np.zeros(N, bool)
    last[starts + lens - 1] = True
    tele = (step > 2) & ~last
    exit_idx = np.full(N, -1, np.int8)
    rows = np.flatnonzero(tele)
    if len(rows):
        dist = np.linalg.norm(qpos[rows + 1, None, :2] - EXIT_XY[None], axis=2)
        exit_idx[rows] = dist.argmin(1)
    i, j = cell(qpos[:, :2])
    trapped = (i == SEALED_IJ[0]) & (j == SEALED_IJ[1])
    return tele.astype(np.uint8), exit_idx, trapped.astype(np.uint8)


def render(job):
    qpos, qvel, res = job
    sys.path.insert(0, str(ROOT))
    if not hasattr(render, "env"):  # one env (and EGL context) per worker process
        from vpointmaze import make_env
        render.env = make_env("teleport", width=res, height=res)
        # software rendering (Mesa llvmpipe): MuJoCo's default 4096^2 shadow maps (two lights) dominate the cost; a
        # 512^2 map keeps the shadows at 64 px output. Set before reset(), which creates the renderer context.
        render.env.unwrapped.model.vis.quality.shadowsize = SHADOWSIZE
        render.env.reset(seed=0)
    u = render.env.unwrapped
    out = np.empty((len(qpos), res, res, 3), np.uint8)
    for k in range(len(qpos)):
        u.set_state(qpos[k], qvel[k])
        out[k] = u.get_ob()
    return out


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
            tele, ex, trap = annotate(d["qpos"], s, l)
            report[n] = {"episodes": int(len(l)), "rows": int(len(d["qpos"])), "teleports": int(tele.sum()),
                         "exits": [int((ex == e).sum()) for e in range(3)], "trapped_rows": int(trap.sum()),
                         "episodes_with_teleport": int(sum(tele[a:a + b].any() for a, b in zip(s, l)))}
            print(n, json.dumps(report[n]), flush=True)
        splits[split] = parts
    n_train = sum(report[n]["teleports"] for n in SOURCES["train"])
    print(f"TRAIN teleports {n_train} (threshold {MIN_TELEPORTS})", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pointmaze_teleport_counts.json").write_text(json.dumps(report, indent=1))
    if n_train < MIN_TELEPORTS:
        print("FALLBACK: too few teleports in OGBench TRAIN; not rendering", flush=True)
        sys.exit(3)

    import h5py
    import hdf5plugin
    for split, parts in splits.items():
        qpos = np.concatenate([p[0]["qpos"] for p in parts])
        qvel = np.concatenate([p[0]["qvel"] for p in parts])
        act = np.concatenate([p[0]["actions"] for p in parts]).astype(np.float32)
        lens = np.concatenate([p[2] for p in parts])
        starts = np.r_[0, np.cumsum(lens)[:-1]]
        N, E = len(qpos), len(lens)
        tele, ex, trap = annotate(qpos, starts, lens)
        path = OUT / f"pointmaze_teleport_{split}.h5"
        tmp = path.with_suffix(".h5.tmp")
        with h5py.File(tmp, "w") as f:
            P = f.create_dataset("pixels", (N, args.res, args.res, 3), np.uint8, chunks=(1, args.res, args.res, 3),
                                 **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
            st = np.concatenate([qpos[:, :2], qvel[:, :2]], 1).astype(np.float32)
            f.create_dataset("action", data=act, chunks=(1000, 2))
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
            f.attrs["generator"] = "fmjepa/render_teleport_h5.py"
            f.attrs["exit_ij"] = json.dumps(EXIT_IJ)
            f.attrs["render"] = json.dumps({"res": args.res, "camera": "vpointmaze 'back' (agent-tracking)",
                                            "backend": os.environ.get("MUJOCO_GL"), "shadowsize": SHADOWSIZE})
            jobs = [(qpos[i:i + args.chunk], qvel[i:i + args.chunk], args.res) for i in range(0, N, args.chunk)]
            done, t_split = 0, time.time()
            with Pool(args.workers) as pool:
                for k, frames in enumerate(pool.imap(render, jobs)):
                    P[k * args.chunk:k * args.chunk + len(frames)] = frames
                    done += len(frames)
                    el = time.time() - t_split
                    if k == 2 * args.workers and split == "train":  # speed guard after the warm-up chunks
                        total_h = el / done * sum(len(p[0]["qpos"]) for s in splits.values() for p in s) / 3600
                        print(f"speed: {done / el:.0f} frames/s, projected total {total_h:.2f} h", flush=True)
                        if total_h > MAX_HOURS:
                            print(f"STOP: projected render time {total_h:.1f} h > {MAX_HOURS} h", flush=True)
                            sys.exit(6)
                    if k % 100 == 0 or done == N:
                        print(f"{split}: rendered {done}/{N}  {el / 60:.1f} min", flush=True)
        os.replace(tmp, path)
        print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB), {E} episodes, {N} rows", flush=True)

    # checks: frames non-blank and varying; stable-worldmodel (LeWM's loader) reads the files
    with h5py.File(OUT / "pointmaze_teleport_train.h5", "r") as f:
        idx = np.sort(np.random.default_rng(0).choice(f["pixels"].shape[0], 200, replace=False))
        fr = np.stack([f["pixels"][int(i)] for i in idx]).astype(np.float32)
        print(f"frame check: mean {fr.mean():.1f} std {fr.std():.1f} per-frame-std min {fr.std((1, 2, 3)).min():.1f} "
              f"distinct {len({fr[i].tobytes() for i in range(len(fr))})}/200", flush=True)
        assert fr.std((1, 2, 3)).min() > 1.0 and fr.std() > 5.0
    import stable_worldmodel as swm
    ds = swm.data.load_dataset("pointmaze_teleport_train.h5", num_steps=4, frameskip=5,
                               keys_to_load=["pixels", "action", "proprio", "state"],
                               keys_to_cache=["action", "proprio", "state"])
    item = ds[len(ds) // 2]
    print("swm load_dataset OK:", len(ds), "windows;", {k: tuple(v.shape) for k, v in item.items()}, flush=True)
    sys.path.insert(0, str(ROOT))
    from teleport_data import LeWMTeleport
    d = LeWMTeleport(3, workers=0)
    print(f"LeWMTeleport OK: train windows {len(d.train_set)} val windows {len(d.val_set)} "
          f"steps/epoch {d.steps_per_epoch(128)}; get() shapes {[tuple(x.shape) for x in d.get(d.val_starts[:4], P=3)]}",
          flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
