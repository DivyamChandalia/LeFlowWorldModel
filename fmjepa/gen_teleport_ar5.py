"""Teleport data at the agent's decision rate: OGBench's pointmaze-teleport navigate + stitch data, regenerated with
each action held for REPEAT = 5 steps (action repeat) and only the frame at each decision stored (frameskip 5).

Why (the user, 2026-12-07): with OGBench's per-step actions, a model step (5 env steps, frameskip 5) is conditioned on
actions the data-collecting agent chose AFTER a mid-block teleport, so the actions leak the random exit (jobs jaya,
whole-cake). With one held decision per block, every action in a block is chosen before anything inside it happens.

The expert is OGBench's own (external/ogbench/data_gen_scripts/generate_locomaze.py, commit 6eda274), reproduced for
the point agent: action = unit vector to the BFS oracle subgoal + N(0, 0.5^2) noise, clipped to [-1, 1]; navigate =
1001-step episodes from a random cell with a random vertex-cell goal, re-sampled whenever it is reached; stitch =
201-step episodes to a goal 4 cells away. The ONLY differences: the action (noise included) is drawn when
step % 5 == 0 and held for 5 steps, and 5x as many episodes (5000 navigate + 25000 stitch; validation = a tenth more,
as OGBench) so that about as many frames are stored as before (~2M), with ~5x as many teleports.

Stored per decision k (env step 5k): qpos, qvel BEFORE acting (as OGBench stores ob_t with a_t), actions (10,) = the
held 2-d action for each of the 5 steps (identical), action2 (2,), teleport (1 if a jump happened during steps
5k..5k+4, detected exactly as a > 2-unit move within one env step), exit_idx (exit landed on, -1 otherwise; 0 = (1,7),
1 = (6,1), 2 = (6,10)), terminals (last stored row of an episode). Episodes are truncated by the env at 1001 / 201
steps, so navigate stores 201 rows and stitch 41 rows per episode (the last row's action ran for 1 step).
Output: $OGBENCH_DIR_AR5 (default ~/.ogbench/data_ar5)/pointmaze-teleport-ar5-{navigate,stitch}-v0[-val].npz
usage: gen_teleport_ar5.py [--workers N]
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPEAT = 5
NOISE = 0.5
KINDS = {"navigate": dict(episodes=5000, steps=1001, seed=1000), "stitch": dict(episodes=25000, steps=201, seed=2000)}
EXIT_XY = np.array([[24.0, 0.0], [0.0, 20.0], [36.0, 20.0]])  # (1,7) sealed, (6,1), (6,10): OGBench teleport_out_ijs
OUT = Path(os.environ.get("OGBENCH_DIR_AR5", Path.home() / ".ogbench/data_ar5"))
CHUNK = 250


def cells(maze_map):
    """all empty cells and vertex (non-hallway) cells, as OGBench's generate_locomaze.py"""
    all_cells, vertex_cells = [], []
    for i in range(maze_map.shape[0]):
        for j in range(maze_map.shape[1]):
            if maze_map[i, j] != 0:
                continue
            all_cells.append((i, j))
            if maze_map[i - 1, j] == 0 and maze_map[i + 1, j] == 0 and maze_map[i, j - 1] == 1 and maze_map[i, j + 1] == 1:
                continue
            if maze_map[i, j - 1] == 0 and maze_map[i, j + 1] == 0 and maze_map[i - 1, j] == 1 and maze_map[i + 1, j] == 1:
                continue
            vertex_cells.append((i, j))
    return all_cells, vertex_cells


def stitch_goal(maze_map, init_ij, all_cells):
    """a cell 4 BFS steps from init_ij (OGBench's stitch goal)"""
    bfs = -np.ones(maze_map.shape, int)
    bfs[init_ij] = 0
    queue, adj = [init_ij], []
    while queue:
        i, j = queue.pop(0)
        for di, dj in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < bfs.shape[0] and 0 <= nj < bfs.shape[1] and maze_map[ni, nj] == 0 and bfs[ni, nj] == -1:
                bfs[ni, nj] = bfs[i, j] + 1
                queue.append((ni, nj))
                if bfs[ni, nj] == 4:
                    adj.append((ni, nj))
    return adj[np.random.randint(len(adj))] if adj else init_ij


def run_chunk(job):
    kind, seed, n_eps, max_steps = job
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    np.random.seed(seed)  # OGBench uses the global RNG for starts, goals, noise and the teleport exit
    env = gymnasium.make("pointmaze-teleport-v0", terminate_at_goal=False, max_episode_steps=max_steps)
    u = env.unwrapped
    maze_map = u.maze_map
    all_cells, vertex_cells = cells(maze_map)
    out = {k: [] for k in ("qpos", "qvel", "action2", "teleport", "exit_idx", "terminals")}
    for _ in range(n_eps):
        init_ij = all_cells[np.random.randint(len(all_cells))]
        goal_ij = (vertex_cells[np.random.randint(len(vertex_cells))] if kind == "navigate"
                   else stitch_goal(maze_map, init_ij, all_cells))
        env.reset(options=dict(task_info=dict(init_ij=init_ij, goal_ij=goal_ij)))
        rows, done, step, action = [], False, 0, None
        while not done:
            if step % REPEAT == 0:  # a decision: OGBench's expert action (+ noise), held for REPEAT steps
                subgoal_xy, _ = u.get_oracle_subgoal(u.get_xy(), u.cur_goal_xy)
                d = subgoal_xy - u.get_xy()
                d = d / (np.linalg.norm(d) + 1e-6)
                action = np.clip(d + np.random.normal(0, NOISE, d.shape), -1, 1)
                cur = {"action2": action.copy(), "teleport": 0, "exit_idx": -1}
            _, _, terminated, truncated, info = env.step(action)
            if step % REPEAT == 0:
                cur["qpos"], cur["qvel"] = np.array(info["prev_qpos"]), np.array(info["prev_qvel"])
                rows.append(cur)
            new_xy = u.get_xy()
            if np.linalg.norm(new_xy - np.asarray(info["prev_qpos"])[:2]) > 2.0:  # teleported during this env step
                cur["teleport"] = 1
                cur["exit_idx"] = int(np.linalg.norm(EXIT_XY - new_xy[None], axis=1).argmin())
            done = terminated or truncated
            if info["success"] and kind == "navigate":
                env.unwrapped.set_goal(vertex_cells[np.random.randint(len(vertex_cells))])
            step += 1
        for k, r in enumerate(rows):
            out["qpos"].append(r["qpos"])
            out["qvel"].append(r["qvel"])
            out["action2"].append(r["action2"])
            out["teleport"].append(r["teleport"])
            out["exit_idx"].append(r["exit_idx"])
            out["terminals"].append(k == len(rows) - 1)
    env.close()
    return {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for kind, cfg in KINDS.items():
        n_train, n_val = cfg["episodes"], cfg["episodes"] // 10
        for split, n, base in (("train", n_train, cfg["seed"]), ("val", n_val, cfg["seed"] + 500)):
            jobs = [(kind, base + c, min(CHUNK, n - c * CHUNK), cfg["steps"]) for c in range((n + CHUNK - 1) // CHUNK)]
            with Pool(args.workers) as pool:
                parts = pool.map(run_chunk, jobs)
            d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            d["actions"] = np.tile(d["action2"], (1, REPEAT)).astype(np.float32)  # the 5 per-step actions (identical)
            for k in ("qpos", "qvel", "action2"):
                d[k] = d[k].astype(np.float32)
            d["teleport"] = d["teleport"].astype(np.uint8)
            d["exit_idx"] = d["exit_idx"].astype(np.int8)
            d["terminals"] = d["terminals"].astype(bool)
            name = f"pointmaze-teleport-ar5-{kind}-v0" + ("-val" if split == "val" else "") + ".npz"
            np.savez_compressed(OUT / name, **d)
            tele = d["teleport"].astype(bool)
            print(f"{name}: {int(d['terminals'].sum())} episodes, {len(tele)} rows, {int(tele.sum())} teleports, "
                  f"exits {np.bincount(d['exit_idx'][tele], minlength=3).tolist()}, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
