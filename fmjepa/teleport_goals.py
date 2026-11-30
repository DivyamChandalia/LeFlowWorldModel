"""Build a held-out teleport-required planning set and verify it by simulation."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ogbench.locomaze.maze import make_maze_env

from maze_paths import bfs_path, maze_graph

# PointMaze adds 0.2 * clipped action to qpos and resets qvel each step.
# Leave extra headroom over the nominal 0.283 diagonal step for collision response.
WALK_STEP_BOUND = 0.35
FS = int(os.environ.get("FMJEPA_FS", 5))


def build_goals(count, budget, seed=0, history=3):
    cache = Path.home() / ".stable_worldmodel/fmjepa_cache_visual-pointmaze-teleport-navigate-v0"
    with np.load(cache / "meta.npz") as meta:
        data = SimpleNamespace(**{key: meta[key] for key in meta.files})
    # The visual wrapper changes only the camera. Goal validation needs only identical physics.
    env = make_maze_env("point", "maze", maze_type="teleport", ob_type="states")
    env.reset(seed=seed, options={"task_id": 1})
    try:
        return select_goals(data, env, count, budget, seed, history)
    finally:
        env.close()


def select_goals(data, env, count, budget, seed, history):
    u = env.unwrapped
    exits = np.asarray(u._teleport_info["teleport_out_xys"])
    _, adjacency = maze_graph(u.maze_map)
    q = data.qpos[:, :2]
    same = data.ep_idx[1:] == data.ep_idx[:-1]
    distance = np.linalg.norm(np.diff(q, axis=0), axis=1)
    jump = same & (distance > 2)
    if np.max(distance[same & ~jump]) > WALK_STEP_BOUND:
        raise ValueError("Recorded non-teleport steps exceed the walking bound")
    events = np.flatnonzero(jump & data.is_val[data.ep_idx[:-1]])
    rng = np.random.default_rng(seed)
    correct_exit_seeds = {}
    for candidate in range(100):
        exit_id = np.random.RandomState(candidate).randint(len(exits))
        correct_exit_seeds.setdefault(exit_id, candidate)

    def walk_excluded(start, goal):
        if np.linalg.norm(start - goal) > budget * WALK_STEP_BOUND + u._goal_tol:
            return True
        dest = u.xy_to_ij(goal)
        # The entire success disk stays in this cell, so disconnected cells cannot reach it on foot.
        if np.max(np.abs(goal - u.ij_to_xy(dest))) + u._goal_tol >= u._maze_unit / 2:
            return False
        return bfs_path(adjacency, u.xy_to_ij(start), dest) is None

    pools = []
    for event in rng.permutation(events):
        episode = int(data.ep_idx[event])
        offset, length = int(data.ep_offset[episode]), int(data.ep_len[episode])
        landing = event + 1
        wanted = int(np.linalg.norm(exits - q[landing], axis=1).argmin())
        choices = []
        for before in range(5, 11):
            start = landing - before
            hist_start = start - (history - 1) * FS
            if hist_start < offset or jump[hist_start:event].any():
                continue
            for after in range(5, 16):
                goal = landing + after
                if goal >= offset + length or goal - start > budget or jump[landing:goal].any():
                    continue
                if np.linalg.norm(q[goal] - exits[wanted]) > 4:
                    continue
                if not walk_excluded(q[start], q[goal]):
                    continue
                if any(not walk_excluded(xy, q[goal]) for i, xy in enumerate(exits) if i != wanted):
                    continue
                choices.append((start, goal, wanted))
        if choices:
            pools.append((int(event), episode, [choices[i] for i in rng.permutation(len(choices))]))

    rows, seen_goals = [], set()
    while len(rows) < count and any(choices for _, _, choices in pools):
        for event, episode, choices in pools:
            while choices and len(rows) < count:
                start, goal, wanted = choices.pop()
                if goal in seen_goals:
                    continue
                env.reset(seed=seed, options={"task_id": 1})
                u.set_state(data.qpos[start], data.qvel[start])
                np.random.seed(correct_exit_seeds[wanted])
                previous = u.get_xy().copy()
                first_exit = None
                for action in data.action[start:goal]:
                    u.step(np.clip(action, -1, 1))
                    current = u.get_xy().copy()
                    if first_exit is None and np.linalg.norm(current - previous) > 2:
                        first_exit = int(np.linalg.norm(exits - current, axis=1).argmin())
                    previous = current
                if first_exit == wanted and np.linalg.norm(previous - q[goal]) <= u._goal_tol:
                    seen_goals.add(goal)
                    rows.append(dict(episode=episode, jump=event, start=int(start), goal=int(goal),
                                     target_exit=wanted, teleport_seed=int(rng.integers(2**31))))
                    break
    if len(rows) != count:
        raise ValueError(f"Only {len(rows)} replay-verified goals for the requested {count}")

    return dict(goals=rows, budget=budget, history=history, goal_seed=seed, walk_step_bound=WALK_STEP_BOUND,
                exits=exits.tolist(), distinct_events=len({r["jump"] for r in rows}),
                distinct_episodes=len({r["episode"] for r in rows}),
                replay_verified=len(rows), exit_counts=np.bincount([r["target_exit"] for r in rows], minlength=3).tolist(),
                paired_rng_initial_correct=int(sum(np.random.RandomState(r["teleport_seed"]).randint(3) == r["target_exit"]
                                                   for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = build_goals(args.episodes, args.budget, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "goals"}, flush=True)
