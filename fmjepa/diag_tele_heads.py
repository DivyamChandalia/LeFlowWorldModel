"""Cross frozen teleport encoders with deterministic, MDN, and flow heads."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lewm_fm import CKPT, FS, FlowHead, LeWMFM, make_data, recalib_bn
from train import ridge_fit, ridge_pred, to_img

EXITS = np.array([[0.0, 20.0], [24.0, 0.0], [36.0, 20.0]])
RUNS = ("T58_lam037", "TR_lewm_lam037")
HEADS = ("mse", "mdn", "flow")
N_SAMPLES = 16
BATCH = 256
SEED = 42


def window_jumps(data, starts, history):
    xy = data.qpos[:, :2]
    stride = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    idx = starts[:, None] + FS * (history - 1) + np.arange(FS)
    hits = stride[idx] > 2
    return np.where(hits.any(1), hits.argmax(1), -1)


def build_windows(data, history, device):
    train = data.train_starts
    validation = data.val_starts
    jump_train = window_jumps(data, train, history)
    jump_val = window_jumps(data, validation, history)
    starts = validation[jump_val >= 0]
    if len(starts) != 251:
        raise ValueError(f"Expected the paper's 251 jump windows, found {len(starts)}")
    post_jump = np.ones(len(data.qpos), dtype=np.int64) * FS
    post_jump[train[jump_train >= 0]] = jump_train[jump_train >= 0] + 1
    post_jump[starts] = jump_val[jump_val >= 0] + 1
    return starts, train[jump_train < 0], train[jump_train >= 0], torch.as_tensor(post_jump, device=device)


@torch.no_grad()
def encode_cache(name, data, device, starts, probe_starts):
    ckpt = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    a = ckpt["args"]
    history = a["H"]
    if history != 3 or a["data"] != "teleport":
        raise ValueError("The cross-head diagnostic requires the paper's 3-frame teleport checkpoints")
    model = LeWMFM(a["enc"], a["pred"], H=history, K_enc=a["K_enc"], K_pred=1, A=data.A,
                   head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False),
                   pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4)).to(device)
    model.load_state_dict(ckpt["model"])
    del ckpt
    model.enc_zero = a.get("enc_zero", False)
    recalib_bn(model, data, device, bs=32, n_batches=64)
    model.eval().requires_grad_(False)
    all_windows = np.r_[data.train_starts, starts]
    frame_ids = np.unique(np.r_[(all_windows[:, None] + FS * np.arange(history + 1)).ravel(), probe_starts])
    cache = torch.empty((len(data.qpos), model.D), device=device)
    generator = torch.Generator(device=device).manual_seed(2)
    for idx in np.array_split(frame_ids, math.ceil(len(frame_ids) / 64)):
        pixels = torch.from_numpy(data.pix[idx])
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            noise = torch.randn(len(idx), model.D, device=device, generator=generator)
            cache[idx] = model.encode(to_img(pixels, device), noise).float()
    return cache


def mlp(in_dim, out_dim, width=384):
    return nn.Sequential(nn.Linear(in_dim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, out_dim))


def mixture_params(head, x, dim):
    logits, location, scale = head(x).split((3, 3 * dim, 3 * dim), dim=-1)
    return logits, location.reshape(-1, 3, dim), scale.reshape(-1, 3, dim).clamp(-3, 1.5)


def fit_head(kind, context, input_dim, dim, device, ordinary, jumps, steps):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    generator = torch.Generator(device=device).manual_seed(SEED)
    if kind == "flow":
        head = FlowHead(dim, input_dim, width=256, hidden=256, depth=1)
    else:
        head = mlp(input_dim, dim if kind == "mse" else 3 + 6 * dim, width=384 if kind == "mse" else 256)
    head.to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=3e-4)
    clock = time.monotonic()
    for step in range(steps):
        # Give rare jump windows the same 25% share for every head and encoder.
        idx = np.r_[rng.choice(ordinary, 3 * BATCH // 4), rng.choice(jumps, BATCH // 4)]
        x, y = context(idx)
        if kind == "mdn":
            logits, mu, log_std = mixture_params(head, x, dim)
            nll = (0.5 * ((y[:, None] - mu) * torch.exp(-log_std)).square() + log_std).sum(-1)
            loss = -torch.logsumexp(logits.log_softmax(-1) - nll, dim=-1).mean() / dim
        elif kind == "flow":
            s = torch.sigmoid(torch.randn(len(x), device=device, generator=generator) - 0.5)
            eta = torch.randn(y.shape, device=device, generator=generator)
            path = (1 - s[:, None]) * eta + s[:, None] * y
            loss = (head(path, s, x) - y).square().mean()
        else:
            loss = (head(x) - y).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            print(f"  {kind} step={step+1}/{steps} loss={loss.item():.4f} elapsed={time.monotonic()-clock:.1f}s", flush=True)
    if not torch.isfinite(loss):
        raise ValueError(f"{kind} did not produce a finite training loss")
    return head.eval()


@torch.no_grad()
def decode_samples(kind, head, x, dim, probe, center, scale):
    rng = torch.Generator(device=x.device).manual_seed(SEED + 1)
    if kind == "mse":
        samples = head(x)[None].expand(N_SAMPLES, -1, -1)
    elif kind == "mdn":
        logits, mu, log_std = mixture_params(head, x, dim)
        picked = torch.multinomial(logits.softmax(-1), N_SAMPLES, replacement=True, generator=rng)
        rows = torch.arange(len(x), device=x.device)[:, None]
        eta = torch.randn((N_SAMPLES, len(x), dim), device=x.device, generator=rng)
        samples = mu[rows, picked].transpose(0, 1) + eta * log_std[rows, picked].transpose(0, 1).exp()
    else:
        samples = torch.stack([
            head.sample(x, torch.randn((len(x), dim), device=x.device, generator=rng), K=8)
            for _ in range(N_SAMPLES)
        ])
    z = samples.flatten(0, 1) * scale + center
    return ridge_pred(probe, z).view(N_SAMPLES, len(x), 2).cpu().numpy()


def metrics(xy, true_exit):
    distance = np.linalg.norm(xy[..., None, :] - EXITS, axis=-1)
    which, valid = distance.argmin(-1), distance.min(-1) < 2
    distinct = np.stack([(valid & (which == j)).any(0) for j in range(3)]).sum(0)
    true_hit = valid & (which == true_exit)
    eligible = valid.any(0)
    share = float((true_hit.sum(0)[eligible] / valid.sum(0)[eligible]).mean()) if eligible.any() else np.nan
    return (float(valid.mean()), float((distinct >= 2).mean()), share,
            float(true_hit.mean()), int(eligible.sum()))


def run(output, steps, device, runs=RUNS):
    history = 3
    data = make_data("teleport", history)
    starts, ordinary, jumps, keep = build_windows(data, history, device)
    probe_starts = np.random.RandomState(0).choice(data.train_starts, 6144, replace=False)
    true_xy = data.qpos[starts + FS * history, :2]
    true_exit = np.linalg.norm(true_xy[:, None, :] - EXITS, axis=-1).argmin(-1)
    print(f"train={len(ordinary)+len(jumps)} windows ({len(jumps)} crossing), val={len(starts)}, "
          f"validation exits={np.bincount(true_exit, minlength=3).tolist()}", flush=True)
    positions, summaries, ceilings = [], [], []
    action = torch.as_tensor(data.act, device=device)
    offsets = FS * torch.arange(history + 1, device=device)
    action_times = torch.arange(FS, device=device)

    for run_name in runs:
        print(f"Encoding {run_name} (training frames and validation jump windows)", flush=True)
        cache = encode_cache(run_name, data, device, starts, probe_starts)
        dim = cache.shape[1]
        train_latent = cache[probe_starts]
        center = train_latent.mean(0)
        scale = (train_latent - center).square().mean().sqrt().clamp_min(1e-6)
        probe = ridge_fit(train_latent, torch.as_tensor(data.qpos[probe_starts, :2], device=device).float())
        del train_latent

        def context(indices):
            idx = torch.as_tensor(indices, device=device)
            frame_idx = idx[:, None] + offsets
            z = (cache[frame_idx] - center) / scale
            blocks = action[frame_idx[:, :-1, None] + action_times]
            blocks[:, -1] *= (action_times < keep[idx, None])[..., None]
            x = torch.cat((z[:, :-1].flatten(1), blocks.flatten(1)), dim=-1)
            return x, z[:, -1]

        x, y = context(starts)
        true_pred_xy = ridge_pred(probe, y * scale + center).cpu().numpy()
        ceiling = metrics(true_pred_xy[None], true_exit)
        ceilings.append(ceiling)
        print(f"  probe ceiling valid={ceiling[0]:.3f} valid_true={ceiling[3]:.3f}", flush=True)
        rows, decoded = [], []
        for kind in HEADS:
            head = fit_head(kind, context, x.shape[1], dim, device, ordinary, jumps, steps)
            xy = decode_samples(kind, head, x, dim, probe, center, scale)
            if not np.isfinite(xy).all():
                raise ValueError(f"Non-finite decoded samples for {run_name} {kind}")
            result = metrics(xy, true_exit)
            rows.append(result)
            decoded.append(xy)
            print(f"{run_name} {kind} valid={result[0]:.3f} multi_exit={result[1]:.3f} "
                  f"true_exit_share={result[2]:.3f} true_exit_mass={result[3]:.3f} valid_windows={result[4]}", flush=True)
        positions.append(decoded)
        summaries.append(rows)
        del cache

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, encoder=runs, head=HEADS, xy=np.asarray(positions), window_start=starts,
                        episode_id=data.ep_idx[starts], true_exit=true_exit, true_xy=true_xy,
                        metric_names=("valid", "multi_exit", "true_exit_share", "true_exit_mass", "valid_windows"),
                        metrics=np.asarray(summaries), probe_ceiling=np.asarray(ceilings),
                        samples_per_head=(1, N_SAMPLES, N_SAMPLES), flow_steps=8, train_updates=steps,
                        train_jump_fraction=0.25, seed=SEED)
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--encoder", choices=RUNS, help="evaluate only this checkpoint")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args.output, args.steps, args.device, (args.encoder,) if args.encoder else RUNS)
