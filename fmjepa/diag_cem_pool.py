"""Measure endpoint ranking and optimism in the final Push-T CEM candidate pool."""
import argparse
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from scipy.stats import spearmanr

from lewm_fm import CKPT
from plan_ogb import load_planner
from plan_pusht import GOAL, HZN, cem, margin, render112, rollout_cost
from train import CACHE, FS, to_img


RUNS = ("L0d_det_det_20k", "LC_flow_lam025_20k", "DF_min9_lam025_20k")
TOP_K = (1, 10, 30)
ENCODE_BATCH = 32
SEED = 42


def heldout_starts(offsets, lengths, states, count):
    episodes = np.random.RandomState(0).permutation(len(offsets))[:50]
    rng = np.random.RandomState(SEED)
    starts = []
    while len(starts) < count:
        episode = int(episodes[rng.randint(len(episodes))])
        usable = int(lengths[episode]) - GOAL - 1 - 2 * FS
        if usable <= 0:
            continue
        start = int(offsets[episode]) + 2 * FS + rng.randint(usable)
        if not margin(states[start], states[start + GOAL])[1]:
            starts.append((episode, start))
    return np.asarray(starts, dtype=np.int64)


def execute_plans(env, state, goal_state, plans, encode, goal_latent):
    """Run the CPU simulator serially and encode batches of terminal frames."""
    simulator = env.unwrapped
    costs, min_margins, terminal_margins = [], [], []
    for batch_start in range(0, len(plans), ENCODE_BATCH):
        frames = []
        for plan in plans[batch_start:batch_start + ENCODE_BATCH]:
            simulator.block.velocity, simulator.block.angular_velocity = (0, 0), 0
            simulator._set_state(state)
            best = np.inf
            for action in plan:
                obs, *_ = env.step(action)
                terminal = margin(obs["state"], goal_state)[0]
                best = min(best, terminal)
            frames.append(render112(simulator))
            min_margins.append(best)
            terminal_margins.append(terminal)
        latents = encode(torch.cat(frames))
        costs.extend((latents - goal_latent).square().sum(-1).cpu().numpy())
    return np.asarray(costs), np.asarray(min_margins), np.asarray(terminal_margins)


def pool_stats(predicted, actual, top_k):
    rho = np.nan
    if np.ptp(predicted) > 0 and np.ptp(actual) > 0:
        rho = float(spearmanr(predicted, actual).statistic)
    # Stable ties retain the original candidate order.
    optimism = (actual - predicted)[np.argsort(predicted, kind="stable")]
    return rho, np.array([optimism[:k].mean() for k in top_k]), np.array([optimism[k:].mean() for k in top_k])


@torch.no_grad()
def run(name, requested_episodes, device):
    torch.manual_seed(SEED)
    ckpt = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    history = ckpt["args"]["H"]
    model, data = load_planner(ckpt, 1, SEED, device)
    model = model.to(device).eval()
    del ckpt
    with np.load(CACHE / "meta.npz") as meta:
        actions = np.nan_to_num(meta["action"].astype(np.float32))
        states = np.column_stack((meta["pos_agent"], meta["block_pose"], meta["vel_agent"])).astype(np.float64)
        starts = heldout_starts(meta["ep_offset"], meta["ep_len"], states, requested_episodes)
    mean, scale = actions.mean(0), actions.std(0) + 1e-6
    lo = torch.tensor(np.tile((-1 - mean) / scale, FS), device=device)
    hi = torch.tensor(np.tile((1 - mean) / scale, FS), device=device)
    generator = torch.Generator(device=device).manual_seed(SEED)

    def encode(pixels):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            return model.encode({"pixels": to_img(pixels, device)[:, None]})["emb"][:, 0].float()

    rows = []
    env = gym.make("swm/PushT-v1")
    try:
        env.reset(seed=SEED)
        for episode, start in starts:
            start_time = time.monotonic()
            goal = start + GOAL
            goal_latent = encode(torch.from_numpy(np.array(data.pix[goal:goal + 1])))[0]
            history_indices = start - FS * np.arange(2, -1, -1)
            zh = encode(torch.from_numpy(data.pix[history_indices]))
            action_history = actions[start - 2 * FS:start]
            ah = torch.from_numpy(((action_history - mean) / scale).reshape(2, -1)).to(device)
            dataset = torch.from_numpy(((actions[start:goal] - mean) / scale).reshape(HZN, -1)).to(device)
            dataset = torch.maximum(torch.minimum(dataset, hi), lo)

            selected, candidates, costs = cem(model, zh, ah, goal_latent, history, lo, hi, generator, return_pool=True)
            references = torch.stack([selected, dataset])
            reference_costs = torch.cat([
                rollout_cost(model, zh, ah, plan[None], goal_latent, history)[0]
                for plan in references
            ])
            normalized = torch.cat([candidates, references]).cpu().numpy()
            plans = (normalized.reshape(-1, GOAL, 2) * scale + mean).clip(-1, 1)
            actual, min_margin, terminal_margin = execute_plans(
                env, states[start], states[goal], plans, encode, goal_latent
            )
            predicted = torch.cat([costs, reference_costs]).cpu().numpy()
            if not (np.isfinite(predicted).all() and np.isfinite(actual).all() and np.isfinite(min_margin).all()):
                raise ValueError(f"Nonfinite rollout at episode {episode}, frame {start}")

            pool = slice(0, len(candidates))
            rho, optimism_top, optimism_rest = pool_stats(predicted[pool], actual[pool], TOP_K)
            row = {
                "actions": plans[pool].reshape(-1, HZN, FS, 2),
                "predicted_cost": predicted[pool],
                "actual_cost": actual[pool],
                "min_margin": min_margin[pool],
                "terminal_margin": terminal_margin[pool],
                "spearman": rho,
                "optimism_top": optimism_top,
                "optimism_rest": optimism_rest,
            }
            for offset, label in enumerate(("selected", "dataset"), start=len(candidates)):
                row[f"{label}_actions"] = plans[offset].reshape(HZN, FS, 2)
                row[f"{label}_predicted_cost"] = predicted[offset]
                row[f"{label}_actual_cost"] = actual[offset]
                row[f"{label}_min_margin"] = min_margin[offset]
                row[f"{label}_terminal_margin"] = terminal_margin[offset]
            rows.append(row)
            print(
                f"{name} {len(rows)}/{len(starts)} episode={episode} frame={start} "
                f"rho={rho:.3f} seconds={time.monotonic() - start_time:.1f}",
                flush=True,
            )
    finally:
        env.close()
    result = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    return dict(result, starts=starts, seed=SEED, top_k=TOP_K, frameskip=FS, iterations=30, elite_count=30, k_pred=1)


def summarize(name, result):
    rho = result["spearman"]
    finite = np.isfinite(rho)
    correlation = f"{np.median(rho[finite]):.3f}" if finite.any() else "undefined"
    starts, candidates = result["predicted_cost"].shape
    better = np.min(result["actual_cost"], axis=1) < result["selected_actual_cost"]
    oracle_success = np.min(result["min_margin"], axis=1) < 1
    latent_best = result["actual_cost"].argmin(axis=1)
    latent_best_success = result["min_margin"][np.arange(starts), latent_best] < 1
    lines = [
        f"- `{name}` ({starts} starts, {np.unique(result['starts'][:, 0]).size} distinct held-out episodes)",
        f"  - Median per-start Spearman ρ {correlation} ({finite.sum()}/{starts} defined).",
        f"  - A candidate beat the selected plan's actual terminal latent cost in {better.sum()}/{starts} starts. "
        f"At least one of the {candidates} candidates reached the simulator goal in {oracle_success.sum()}/{starts}. "
        f"The minimum actual latent-cost candidate reached it in {latent_best_success.sum()}/{starts}.",
    ]
    for idx, k in enumerate(result["top_k"]):
        top, rest = result["optimism_top"][:, idx], result["optimism_rest"][:, idx]
        lines.append(
            f"  - Top-{k} / rest optimism {np.median(top):.2f} / {np.median(rest):.2f} "
            f"(median paired difference {np.median(top - rest):+.2f})."
        )
    for ref, label in (("selected", "Selected elite mean"), ("dataset", "Dataset actions")):
        predicted, actual, margin = (result[f"{ref}_{key}"] for key in ("predicted_cost", "actual_cost", "min_margin"))
        lines.append(
            f"  - {label} median predicted / actual cost {np.median(predicted):.2f} / {np.median(actual):.2f}, "
            f"median min margin {np.median(margin):.2f}, simulator success {(margin < 1).sum()}/{starts}."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=RUNS)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or HZN * FS != GOAL:
        parser.error("Require positive episode count and a rollout horizon equal to the goal offset")
    if args.device == "cpu":
        torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in args.runs:
        print(f"Starting {name}", flush=True)
        result = run(name, args.episodes, args.device)
        temporary = args.output_dir / f".{name}.tmp.npz"
        np.savez_compressed(temporary, **result)
        temporary.replace(args.output_dir / f"{name}.npz")
        summary = summarize(name, result)
        summaries.append(summary)
        print(summary, flush=True)
    summary = args.output_dir / "summary.md"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(
        "Optimism is actual minus predicted terminal squared latent cost. "
        "Each group's mean is taken within a start, then summarized by the median across starts. "
        "Simulator success is a goal margin below one at any open-loop step.\n\n"
        + "\n".join(summaries) + "\n"
    )
    temporary.replace(summary)


if __name__ == "__main__":
    main()
