"""Real-environment episodes for the teleport actor-critic (fmjepa/teleport_ac.py): OGBench pointmaze-teleport at the
decision rate of the training data (fmjepa/gen_teleport_ar5.py): one action per decision, held for REPEAT = 5 env steps.

Dynamics: OGBench's state env pointmaze-teleport-v0 unchanged (TimeLimit 1000 env steps = 200 decisions, success =
within 1 unit of the goal, episode ends at success; tasks 1-5 = OGBench's evaluation tasks, start position noised by
OGBench's reset). Observations: the frame of the current (qpos, qvel) rendered by the visual env exactly as the training
frames were (fmjepa/render_teleport_h5.py: vpointmaze 'back' camera, 64 px, shadow map 512, software EGL / Mesa
llvmpipe), so the policy sees the training distribution.

Worker processes are started with the spawn method, the software-EGL environment set for them only (the variables of
experiments/v2/teleport/data_ar5.sh); this module imports numpy only, so the workers stay light. Episodes run in
synchronous rounds: every round each active slot gets one decision (an action from the caller's policy, or OGBench's
oracle expert computed in the worker) and returns its next frame, or its episode summary when it ends.

Reference policies (state-based, no frames): OGBench's oracle expert (unit vector to the BFS subgoal, no noise) on
  expert_naive  the true maze map: the BFS treats the teleporter cells (4,6), (5,1) as ordinary corridor, so it walks
                into a teleporter whenever that is on the shortest path (as the data-collecting expert did)
  expert_avoid  the map with the two teleporter cells walled off: never teleports
"""
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
REPEAT, RES = 5, 64
MAX_STEPS = int(os.environ.get("AC_MAX_STEPS", 1000))  # OGBench's limit; shorter only for the job's smoke check
SHADOWSIZE = int(os.environ.get("RENDER_SHADOWSIZE", 512))
EXIT_XY = np.array([[24.0, 0.0], [0.0, 20.0], [36.0, 20.0]])  # (1,7) sealed, (6,1), (6,10)
TELE_IN_IJ = ((4, 6), (5, 1))
SEALED_IJ = (1, 7)
RENDER_ENV = {  # software EGL, as experiments/v2/teleport/data_ar5.sh rendered the training frames
    "LD_LIBRARY_PATH": str(REPO / "home/glenv/lib"), "MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1",
    "GALLIUM_DRIVER": "llvmpipe", "LP_NUM_THREADS": "1", "XDG_RUNTIME_DIR": "/dev/shm",
    "__EGL_VENDOR_LIBRARY_DIRS": str(REPO / "home/glenv/share/glvnd/egl_vendor.d"),
    "RENDER_SHADOWSIZE": str(SHADOWSIZE), "OMP_NUM_THREADS": "1"}
KINDS = ("policy", "expert_naive", "expert_avoid")


def xy_to_ij(xy):  # OGBench teleport maze: maze_unit 4, offsets (4, 4)
    return int((xy[1] + 4 + 2) // 4), int((xy[0] + 4 + 2) // 4)


def ij_to_xy(ij):
    return np.array([4.0 * ij[1] - 4.0, 4.0 * ij[0] - 4.0])


def oracle_action(maze_map, xy, goal_xy):
    """OGBench's get_oracle_subgoal on a given map (unreachable cells = +inf), as a unit-vector action"""
    si, gi = xy_to_ij(xy), xy_to_ij(goal_xy)
    H, W = maze_map.shape
    bfs = np.full((H, W), np.inf)
    bfs[gi] = 0
    queue = [gi]
    while queue:
        i, j = queue.pop(0)
        for di, dj in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and maze_map[ni, nj] == 0 and bfs[ni, nj] == np.inf:
                bfs[ni, nj] = bfs[i, j] + 1
                queue.append((ni, nj))
    sub = si
    for di, dj in ((-1, 0), (0, -1), (1, 0), (0, 1)):
        ni, nj = si[0] + di, si[1] + dj
        if 0 <= ni < H and 0 <= nj < W and maze_map[ni, nj] == 0 and bfs[ni, nj] < bfs[sub]:
            sub = (ni, nj)
    d = ij_to_xy(sub) - xy
    return np.clip(d / (np.linalg.norm(d) + 1e-6), -1, 1)


def _worker(conn):
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    sys.path.insert(0, str(ROOT))
    state = {"rend": None}
    envs, eps, maps = {}, {}, {}

    def frame(u):
        if state["rend"] is None:  # one visual env per worker, built as render_teleport_h5.render() builds it
            from vpointmaze import make_env
            r = make_env("teleport", width=RES, height=RES)
            r.unwrapped.model.vis.quality.shadowsize = SHADOWSIZE  # before reset(), which creates the context
            r.reset(seed=0)
            state["rend"] = r
        ru = state["rend"].unwrapped
        ru.set_state(u.data.qpos.copy(), u.data.qvel.copy())
        return ru.get_ob()

    def summary(e, u):
        xy = u.get_xy().copy()
        return {"success": bool(e["success"]), "env_steps": e["steps"], "decisions": e["dec"],
                "success_step": e["success_step"], "teleports": e["tele"], "exits": e["exits"],
                "first_teleport_decision": e["first_tele"], "trapped": xy_to_ij(xy) == SEALED_IJ,
                "final_xy": xy.tolist(), "goal_xy": np.asarray(u.cur_goal_xy).tolist(), "task": e["task"],
                "seed": e["seed"], "kind": e["kind"], "start_xy": e["start_xy"]}

    while True:
        cmd, arg = conn.recv()
        if cmd == "close":
            break
        out = {}
        resets, steps = arg
        for slot, task, seed, kind in resets:
            if slot not in envs:
                envs[slot] = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=MAX_STEPS)
            env = envs[slot]
            u = env.unwrapped
            if not maps:
                maps["expert_naive"] = u.maze_map.copy()
                m = u.maze_map.copy()
                for ij in TELE_IN_IJ:
                    m[ij] = 1
                maps["expert_avoid"] = m
            np.random.seed(seed)  # OGBench draws the start noise and the teleport exit from the global RNG
            # task: OGBench's task id, or a ((start_i, start_j), (goal_i, goal_j)) cell pair (fmjepa/teleport_ac_wide.py),
            # reset by OGBench in the same way (start noise added to the start cell's centre)
            opts = (dict(task_info=dict(init_ij=tuple(task[0]), goal_ij=tuple(task[1])))
                    if isinstance(task, (tuple, list)) else dict(task_id=task))
            env.reset(seed=seed, options=opts)
            eps[slot] = {"task": task, "seed": seed, "kind": kind, "steps": 0, "dec": 0, "success": False,
                         "success_step": None, "tele": 0, "exits": [], "first_tele": None,
                         "start_xy": u.get_xy().tolist()}
            out[slot] = {"done": False, "frame": frame(u) if kind == "policy" else None, "task": task,
                         "goal": np.asarray(u.cur_goal_xy, np.float32), "xy": u.get_xy().copy(), "first": True}
        for slot, action in steps:
            env, e = envs[slot], eps[slot]
            u = env.unwrapped
            a = (np.clip(np.asarray(action, np.float64), -1, 1) if e["kind"] == "policy"
                 else oracle_action(maps[e["kind"]], u.get_xy(), np.asarray(u.cur_goal_xy)))
            done = False
            for _ in range(REPEAT):
                xy0 = u.get_xy().copy()
                _, _, term, trunc, info = env.step(a)
                e["steps"] += 1
                xy1 = u.get_xy()
                if np.linalg.norm(xy1 - xy0) > 2.0:  # teleported during this env step
                    e["tele"] += 1
                    e["exits"].append(int(np.linalg.norm(EXIT_XY - xy1[None], axis=1).argmin()))
                    if e["first_tele"] is None:
                        e["first_tele"] = e["dec"]
                if info.get("success", 0.0) > 0 and not e["success"]:
                    e["success"], e["success_step"] = True, e["steps"]
                if term or trunc:
                    done = True
                    break
            e["dec"] += 1
            if done:
                out[slot] = {"done": True, "summary": summary(e, u)}
            else:
                out[slot] = {"done": False, "frame": frame(u) if e["kind"] == "policy" else None, "task": e["task"],
                             "goal": np.asarray(u.cur_goal_xy, np.float32), "xy": u.get_xy().copy(), "first": False}
        conn.send(out)
    conn.close()


COLLECT = {"policy_dec": int(os.environ.get("FT_POLICY_DEC", 200)), "explore_dec": int(os.environ.get("FT_EXPLORE_DEC", 100)),
           "hold": 10, "stuck_dec": 10, "stuck_move": 0.2}


def _collect_worker(conn):
    """VecEnv protocol (episodes (task, seed, kind), one decision per round) for data collection (fmjepa/teleport_ft.py):
    kind "policy" (the caller's actions) or "explore" (a random unit direction held COLLECT['hold'] decisions, drawn here).
    Start and goal as the data generator (gen_teleport_ar5.py, navigate): a random open cell, a random vertex-cell goal;
    OGBench's global RNG seeded per episode (start noise, teleport exits). terminate_at_goal=False: every decision runs its
    5 env steps. A policy episode ends at the goal (after that decision), after COLLECT['stuck_dec'] decisions in a row
    that each move < COLLECT['stuck_move'] units, or after COLLECT['policy_dec'] decisions; an explore episode after
    COLLECT['explore_dec'] decisions. The summary is the whole episode in the training-data layout: per row the state
    BEFORE acting (qpos, qvel), its frame, the decision taken from it (action2), teleport / exit_idx of that decision;
    plus a final row with the state after the last decision (action NaN), so the last transition is a training target."""
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    sys.path.insert(0, str(ROOT))
    from vpointmaze import make_env
    r = make_env("teleport", width=RES, height=RES)  # as _worker's frame()
    r.unwrapped.model.vis.quality.shadowsize = SHADOWSIZE
    r.reset(seed=0)
    ru = r.unwrapped
    envs, eps = {}, {}

    def frame(u):
        ru.set_state(u.data.qpos.copy(), u.data.qvel.copy())
        return np.array(ru.get_ob(), copy=True)

    def row(u):
        return {"qpos": u.data.qpos.copy(), "qvel": u.data.qvel.copy(), "frame": frame(u)}

    def obs(e, u, first):
        return {"done": False, "frame": e["rows"][-1]["frame"], "task": e["task"],
                "goal": np.asarray(u.cur_goal_xy, np.float32), "xy": u.get_xy().copy(), "first": first}

    def finish(e, u):
        e["rows"].append(row(u))  # state after the last decision; no action from it
        R = e["rows"]
        xy = u.get_xy().copy()
        return {"kind": e["kind"], "seed": e["seed"], "success": e["success"], "decisions": len(R) - 1,
                "teleports": int(sum(x.get("teleport", 0) for x in R)), "stuck_end": e["stuck"] >= COLLECT["stuck_dec"],
                "trapped": xy_to_ij(xy) == SEALED_IJ, "start_ij": list(e["start_ij"]), "goal_ij": list(e["goal_ij"]),
                "frames": np.stack([x["frame"] for x in R]), "qpos": np.stack([x["qpos"] for x in R]),
                "qvel": np.stack([x["qvel"] for x in R]),
                "action2": np.stack([x.get("action2", np.full(2, np.nan)) for x in R]).astype(np.float32),
                "teleport": np.array([x.get("teleport", 0) for x in R], np.uint8),
                "exit_idx": np.array([x.get("exit_idx", -1) for x in R], np.int8)}

    while True:
        cmd, arg = conn.recv()
        if cmd == "close":
            break
        out = {}
        resets, steps = arg
        for slot, task, seed, kind in resets:
            if slot not in envs:
                envs[slot] = gymnasium.make("pointmaze-teleport-v0", terminate_at_goal=False,
                                            max_episode_steps=REPEAT * (max(COLLECT["policy_dec"], COLLECT["explore_dec"]) + 2))
            env = envs[slot]
            u = env.unwrapped
            if "cells" not in eps:
                m = u.maze_map
                cells = [(i, j) for i in range(m.shape[0]) for j in range(m.shape[1]) if m[i, j] == 0]
                hall = lambda i, j: ((m[i - 1, j] == 0 and m[i + 1, j] == 0 and m[i, j - 1] == 1 and m[i, j + 1] == 1)  # noqa: E731
                                     or (m[i, j - 1] == 0 and m[i, j + 1] == 0 and m[i - 1, j] == 1 and m[i + 1, j] == 1))
                vert = [c for c in cells if not hall(*c)]  # gen_teleport_ar5.cells(): non-hallway cells
                eps["cells"], eps["vert"] = cells, vert
            rng = np.random.default_rng(seed)
            start_ij = eps["cells"][rng.integers(len(eps["cells"]))]
            goal_ij = eps["vert"][rng.integers(len(eps["vert"]))]
            np.random.seed(seed)  # OGBench: start noise and teleport exits from the global RNG
            env.reset(options=dict(task_info=dict(init_ij=start_ij, goal_ij=goal_ij)))
            eps[slot] = {"task": task, "seed": seed, "kind": kind, "rng": rng, "rows": [row(u)], "success": False,
                         "stuck": 0, "dir": None, "start_ij": start_ij, "goal_ij": goal_ij}
            out[slot] = obs(eps[slot], u, True)
        for slot, action in steps:
            env, e = envs[slot], eps[slot]
            u = env.unwrapped
            k = len(e["rows"]) - 1  # decisions taken so far
            if e["kind"] == "explore":
                if k % COLLECT["hold"] == 0:
                    th = e["rng"].uniform(0, 2 * np.pi)
                    e["dir"] = np.array([np.cos(th), np.sin(th)])
                a = e["dir"]
            else:
                a = np.clip(np.asarray(action, np.float64), -1, 1)
            cur = e["rows"][-1]
            cur["action2"], cur["teleport"], cur["exit_idx"] = a.astype(np.float32), 0, -1
            xy_start = u.get_xy().copy()
            for _ in range(REPEAT):
                xy0 = u.get_xy().copy()
                _, _, _, _, info = env.step(a)
                xy1 = u.get_xy()
                if np.linalg.norm(xy1 - xy0) > 2.0:
                    cur["teleport"] = 1
                    cur["exit_idx"] = int(np.linalg.norm(EXIT_XY - xy1[None], axis=1).argmin())
                if e["kind"] == "policy" and info.get("success", 0.0) > 0:
                    e["success"] = True
            moved = np.linalg.norm(u.get_xy() - xy_start)
            e["stuck"] = e["stuck"] + 1 if (moved < COLLECT["stuck_move"] and not cur["teleport"]) else 0
            k += 1
            if e["kind"] == "policy":
                done = e["success"] or e["stuck"] >= COLLECT["stuck_dec"] or k >= COLLECT["policy_dec"]
            else:
                done = k >= COLLECT["explore_dec"]
            if done:
                out[slot] = {"done": True, "summary": finish(e, u)}
            else:
                e["rows"].append(row(u))
                out[slot] = obs(e, u, False)
        conn.send(out)
    conn.close()


def _start_worker(conn, jobs):
    """the reset states of (task, seed) episodes, exactly as _worker resets them, and their first frame"""
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    sys.path.insert(0, str(ROOT))
    from vpointmaze import make_env
    env = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=MAX_STEPS)
    u = env.unwrapped
    r = make_env("teleport", width=RES, height=RES)  # as _worker's frame(): shadow size before reset, reset(seed=0) once
    r.unwrapped.model.vis.quality.shadowsize = SHADOWSIZE
    r.reset(seed=0)
    ru = r.unwrapped
    frames, sxy, gxy = [], [], []
    for task, seed in jobs:
        np.random.seed(seed)
        env.reset(seed=seed, options=dict(task_id=task))
        ru.set_state(u.data.qpos.copy(), u.data.qvel.copy())
        frames.append(np.array(ru.get_ob(), copy=True))
        sxy.append(u.get_xy().copy())
        gxy.append(np.asarray(u.cur_goal_xy, np.float64).copy())
    conn.send((np.stack(frames), np.stack(sxy), np.stack(gxy), np.asarray(u.maze_map).copy()))
    conn.close()


def _episode_worker(conn, task, seed, acts):
    """one (task, seed) episode reset exactly as _worker resets it, replaying the given decisions (each held REPEAT env
    steps): the frame before the first decision and after each decision"""
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    sys.path.insert(0, str(ROOT))
    from vpointmaze import make_env
    env = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=MAX_STEPS)
    u = env.unwrapped
    r = make_env("teleport", width=RES, height=RES)  # as _worker's frame()
    r.unwrapped.model.vis.quality.shadowsize = SHADOWSIZE
    r.reset(seed=0)
    ru = r.unwrapped

    def frame():
        ru.set_state(u.data.qpos.copy(), u.data.qvel.copy())
        return np.array(ru.get_ob(), copy=True)
    np.random.seed(seed)
    opts = (dict(task_info=dict(init_ij=tuple(task[0]), goal_ij=tuple(task[1])))
            if isinstance(task, (tuple, list)) else dict(task_id=task))  # as _worker: a task id or a cell pair
    env.reset(seed=seed, options=opts)
    frames, xy = [frame()], [u.get_xy().copy()]
    for a in acts:
        for _ in range(REPEAT):
            _, _, term, trunc, _ = env.step(np.asarray(a, np.float64))
            if term or trunc:
                break
        frames.append(frame())
        xy.append(u.get_xy().copy())
        if term or trunc:
            break
    conn.send((np.stack(frames), np.stack(xy)))
    conn.close()


def render_episode(task, seed, acts):
    """frames (T+1, 64, 64, 3) uint8 and positions (T+1, 2) of a replayed episode (fmjepa/teleport_view.py): the start
    and the state after each decision, rendered as the real-maze episodes (one spawned process, software EGL)"""
    ctx = mp.get_context("spawn")
    old = {k: os.environ.get(k) for k in RENDER_ENV}
    os.environ.update(RENDER_ENV)
    try:
        a, b = ctx.Pipe()
        p = ctx.Process(target=_episode_worker, args=(b, task if isinstance(task, (tuple, list)) else int(task), int(seed),
                                                       np.asarray(acts)), daemon=True)
        p.start()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out = a.recv()
    p.join(timeout=30)
    return out


def render_starts(jobs):
    """(task, seed) pairs -> first frames (n, 64, 64, 3) uint8, start xy (n, 2), goal xy (n, 2), maze map: the same
    starts and frames as VecEnv episodes with these seeds (one spawned process, software EGL as the workers)"""
    ctx = mp.get_context("spawn")
    old = {k: os.environ.get(k) for k in RENDER_ENV}
    os.environ.update(RENDER_ENV)
    try:
        a, b = ctx.Pipe()
        p = ctx.Process(target=_start_worker, args=(b, list(jobs)), daemon=True)
        p.start()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out = a.recv()
    p.join(timeout=30)
    return out


class VecEnv:
    """n_workers spawned processes x slots_per_worker concurrent episodes"""

    def __init__(self, n_workers, slots_per_worker, target=None):
        ctx = mp.get_context("spawn")
        old = {k: os.environ.get(k) for k in RENDER_ENV}
        os.environ.update(RENDER_ENV)  # inherited by the spawned workers only (restored below)
        try:
            self.pipes, self.procs = [], []
            for _ in range(n_workers):
                a, b = ctx.Pipe()
                p = ctx.Process(target=target or _worker, args=(b,), daemon=True)
                p.start()
                self.pipes.append(a)
                self.procs.append(p)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.spw = slots_per_worker
        self.n_slots = n_workers * slots_per_worker

    def run(self, episodes, policy=None):
        """episodes: list of (task, seed, kind). policy(frames uint8 (n,64,64,3), goals (n,2), first (n,) bool,
        slots (n,) int, tasks (n,) int) -> actions (n,2), called once per round for the policy slots. Returns the
        episode summaries in order."""
        pending = list(enumerate(episodes))
        free = list(range(self.n_slots))[::-1]
        active, obs, results = {}, {}, [None] * len(episodes)
        while pending or active:
            steps = {}
            pol = [s for s in active if episodes[active[s]][2] == "policy"]
            if pol:
                acts = policy(np.stack([obs[s]["frame"] for s in pol]), np.stack([obs[s]["goal"] for s in pol]),
                              np.array([obs[s]["first"] for s in pol]), np.array(pol),
                              np.array([obs[s]["task"] for s in pol]))
                for s, a in zip(pol, acts):
                    steps[s] = a
            for s in active:
                if s not in steps:
                    steps[s] = None
            resets = {}
            while pending and free:
                s = free.pop()
                i, ep = pending.pop(0)
                resets[s] = ep
                active[s] = i
            for w, pipe in enumerate(self.pipes):
                lo, hi = w * self.spw, (w + 1) * self.spw
                pipe.send(("round", ([(s, *ep) for s, ep in resets.items() if lo <= s < hi],
                                     [(s, a) for s, a in steps.items() if lo <= s < hi])))
            for pipe in self.pipes:
                for s, o in pipe.recv().items():
                    if o["done"]:
                        results[active.pop(s)] = o["summary"]
                        obs.pop(s, None)
                        free.append(s)
                    else:
                        obs[s] = o
        return results

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
