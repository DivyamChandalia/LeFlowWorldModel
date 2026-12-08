"""Real-maze evaluation of the teleport actor-critics on many random start-goal pairs instead of OGBench's five tasks
(the user, 2026-12-08: "we should check over way more tasks", then "submit"). CPU only, float32, exactly as the final
checks (fmjepa/teleport_ac_final.py): the same frozen world model, position probe, normalisers and actor for each saved
policy, the same real-environment workers (fmjepa/teleport_env.py, 5 env steps per decision, 200 decisions, success =
within 1 unit of the goal); only the episodes differ.

Pairs: N_PAIRS (start cell, goal cell) pairs drawn uniformly (seed PAIR_SEED) from the open cells of OGBench's teleport
maze other than the sealed cell (1,7) and the two teleporter cells, start != goal, the goal reachable from the start
without a teleporter and at least MIN_DIST cells away (so every pair has a safe route). One episode per pair, episode seed
EP_SEED + pair index, the same for every policy (OGBench's start noise and teleport exit draws are then identical).
OGBench's two oracles run on the same episodes: expert_naive (walks into a teleporter when it is on its shortest path)
and expert_avoid (teleporter cells walled off). A pair "has a teleporter on the oracle's route" when expert_naive enters
one on it.

Subcommands (via teleport_ac_wide_run.py):
  pairs OUT                      draw the pairs -> OUT/pairs.json
  experts OUT                    both oracles on the pairs -> OUT/experts.json
  policy OUT RUN_DIR UPD NAME    one saved policy (RUN_DIR/ac_UPD.pt) on the pairs -> OUT/NAME.json
  table OUT                      -> v2/paper_data/teleport/ac_wide.{csv,md} (or OUT/tables/ under SMOKE=1)
env: N_PAIRS (500), PAIR_SEED (0), EP_SEED (300000), MIN_DIST (2), and teleport_ac's AC_WORKERS / AC_SLOTS / AC_THREADS,
SMOKE=1 / AC_MAX_STEPS for the job's smoke check."""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

N_PAIRS = int(os.environ.get("N_PAIRS", 500))
PAIR_SEED = int(os.environ.get("PAIR_SEED", 0))
EP_SEED = int(os.environ.get("EP_SEED", 300000))
MIN_DIST = int(os.environ.get("MIN_DIST", 2))
SMOKE = os.environ.get("SMOKE", "0") == "1"
REPO = Path(__file__).resolve().parents[1]
POLICIES = (("lewm_pi0", "LeWM", "before correction"), ("seqflow_pi0", "seq-flow", "before correction"),
            ("df_pi0", "DF seq-flow", "before correction"), ("lewm_pi1", "LeWM", "after correction"),
            ("seqflow_pi1", "seq-flow", "after correction"), ("df_pi1", "DF seq-flow", "after correction"))


def bfs(maze, src):
    """grid distance (cells) from src over open cells (maze == 0); inf where unreachable"""
    H, W = maze.shape
    d = np.full((H, W), np.inf)
    d[src] = 0
    q = [src]
    while q:
        i, j = q.pop(0)
        for di, dj in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and maze[ni, nj] == 0 and d[ni, nj] == np.inf:
                d[ni, nj] = d[i, j] + 1
                q.append((ni, nj))
    return d


def draw_pairs(out):
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    from teleport_env import SEALED_IJ, TELE_IN_IJ
    maze = np.asarray(gymnasium.make("pointmaze-teleport-v0").unwrapped.maze_map).copy()
    avoid = maze.copy()
    for ij in TELE_IN_IJ:
        avoid[ij] = 1
    cells = [(i, j) for i in range(maze.shape[0]) for j in range(maze.shape[1])
             if maze[i, j] == 0 and (i, j) != tuple(SEALED_IJ) and (i, j) not in TELE_IN_IJ]
    rng = np.random.default_rng(PAIR_SEED)
    pairs, tries = [], 0
    while len(pairs) < N_PAIRS:
        tries += 1
        s, g = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        d = bfs(avoid, g)[s]
        if s != g and np.isfinite(d) and d >= MIN_DIST:
            pairs.append({"start_ij": [int(s[0]), int(s[1])], "goal_ij": [int(g[0]), int(g[1])], "safe_dist": int(d)})
    meta = {"n": len(pairs), "pair_seed": PAIR_SEED, "ep_seed": EP_SEED, "min_dist": MIN_DIST, "open_cells": len(cells),
            "draws": tries, "pairs": pairs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(pairs)} pairs from {len(cells)} cells ({tries} draws), safe-route distance "
          f"{np.mean([p['safe_dist'] for p in pairs]):.1f} cells on average", flush=True)


def episodes(out, kind):
    pairs = json.loads((out / "pairs.json").read_text())["pairs"]
    return [((tuple(p["start_ij"]), tuple(p["goal_ij"])), EP_SEED + i, kind) for i, p in enumerate(pairs)]


def slim(r, i):
    return {"pair": i, "success": bool(r["success"]), "teleports": int(r["teleports"]), "trapped": bool(r["trapped"]),
            "exits": r["exits"], "decisions": int(r["decisions"]), "seed": int(r["seed"])}


def run_experts(out):
    from teleport_ac import SLOTS, WORKERS
    from teleport_env import VecEnv
    vec = VecEnv(WORKERS, 4 * SLOTS)
    res = {}
    for kind in ("expert_naive", "expert_avoid"):
        t0 = time.time()
        r = vec.run(episodes(out, kind))
        res[kind] = [slim(x, i) for i, x in enumerate(r)]
        print(f"{kind}: success {np.mean([x['success'] for x in r]):.3f}, teleport "
              f"{np.mean([x['teleports'] > 0 for x in r]):.3f}, trapped {np.mean([x['trapped'] for x in r]):.3f} | "
              f"{time.time() - t0:.0f}s", flush=True)
    vec.close()
    (out / "experts.json").write_text(json.dumps(res, indent=1))


def run_policy(out, run_dir, upd, name):
    import torch
    import teleport_ac_final as taf  # sets teleport_ac / probe_eval_teleport to the CPU in float32
    ac = taf.ac
    torch.set_num_threads(int(os.environ.get("AC_THREADS", 3)))
    torch.manual_seed(0)
    np.random.seed(0)
    fc = taf.FinalCheck(Path(run_dir), int(upd), out / f"work_{name}")
    fc.actor.eval()
    zprev = torch.zeros(fc.vec.n_slots, fc.D)

    @torch.no_grad()
    def policy(frames, goals, first, slots, tasks):  # as teleport_ac.Trainer.evaluate's policy
        fr = torch.from_numpy(frames).permute(0, 3, 1, 2)
        with torch.autocast(**ac.AMP):
            z = fc.wm.encode(taf.to_img(fr, ac.DEV, size=112)).float()
        s = torch.from_numpy(slots)
        fst = torch.from_numpy(first)
        zp = torch.where(fst[:, None], z, zprev[s])
        zprev[s] = z
        g = torch.from_numpy(goals).float()
        return fc.actor.mode(fc.feats(z, zp, fc.probe(z), g)).cpu().numpy()

    t0 = time.time()
    r = fc.vec.run(episodes(out, "policy"), policy)
    fc.vec.close()
    res = {"name": name, "run_dir": str(run_dir), "upd": int(upd), "spec": fc.spec, "K": fc.K, "arm": fc.arm,
           "device": "cpu-fp32", "sec": time.time() - t0, "episodes": [slim(x, i) for i, x in enumerate(r)]}
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"{name} ({fc.arm}, K {fc.K}): success {np.mean([x['success'] for x in r]):.3f}, teleport "
          f"{np.mean([x['teleports'] > 0 for x in r]):.3f}, trapped {np.mean([x['trapped'] for x in r]):.3f} | "
          f"{res['sec']:.0f}s", flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):  # exact two-sided test on the discordant pairs
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def table(out):
    ex = json.loads((out / "experts.json").read_text())
    tele = np.array([e["teleports"] > 0 for e in ex["expert_naive"]])  # the oracle's route enters a teleporter
    n = len(tele)
    rows, succ = [], {}

    def row(label, stage, eps):
        s = np.array([e["success"] for e in eps])
        k = int(s.sum())
        lo, hi = wilson(k, n)
        r = {"policy": label, "stage": stage, "pairs": n, "success": round(k / n, 4), "ci_lo": round(lo, 4),
             "ci_hi": round(hi, 4)}
        for lab, m in (("teleporter on oracle route", tele), ("no teleporter on oracle route", ~tele)):
            r[f"success, {lab} (n={int(m.sum())})"] = round(float(s[m].mean()), 4) if m.any() else None
        r["entered teleporter"] = round(float(np.mean([e["teleports"] > 0 for e in eps])), 4)
        r["ends in trap"] = round(float(np.mean([e["trapped"] for e in eps])), 4)
        rows.append(r)
        return s

    row("oracle avoiding teleporters", "reference", ex["expert_avoid"])
    row("oracle taking teleporters", "reference", ex["expert_naive"])
    for name, label, stage in POLICIES:
        p = out / f"{name}.json"
        if p.exists():
            succ[name] = row(label, stage, json.loads(p.read_text())["episodes"])
    tests = []
    for a, b in (("df_pi0", "lewm_pi0"), ("seqflow_pi0", "lewm_pi0"), ("df_pi1", "lewm_pi1"), ("seqflow_pi1", "lewm_pi1"),
                 ("df_pi1", "df_pi0")):
        if a in succ and b in succ:
            only_a, only_b = int((succ[a] & ~succ[b]).sum()), int((~succ[a] & succ[b]).sum())
            tests.append(f"{a} vs {b}: only {a} {only_a}, only {b} {only_b}, McNemar p {mcnemar(only_a, only_b):.4f}")
    dst = (out / "tables") if SMOKE else (REPO / "v2/paper_data/teleport")
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "ac_wide.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |" for r in rows]
    meta = json.loads((out / "pairs.json").read_text())
    md += ["", f"Real-maze success on {n} random start-goal pairs (fmjepa/teleport_ac_wide.py): open cells other than the "
           f"sealed cell and the teleporter cells, a safe route of >= {meta['min_dist']} cells, pair seed "
           f"{meta['pair_seed']}, one episode per pair (seed {meta['ep_seed']} + pair), the same for every row; 200 "
           f"decisions; 95% Wilson intervals over pairs. Policies: the final (15,000-update) actor-critics before and "
           f"after one round of real-data correction, CPU float32. Paired tests on the same pairs:", ""]
    md += [f"- {t}" for t in tests]
    (dst / "ac_wide.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main():
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "pairs":
        draw_pairs(out)
    elif cmd == "experts":
        run_experts(out)
    elif cmd == "policy":
        run_policy(out, sys.argv[3], sys.argv[4], sys.argv[5])
    elif cmd == "table":
        table(out)
    else:
        raise SystemExit(f"unknown subcommand {cmd}")
