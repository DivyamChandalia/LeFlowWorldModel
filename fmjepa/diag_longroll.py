"""Save per-window Push-T rollout errors for episode-weighted inference.

Usage: diag_longroll.py <out_dir> <run> [<run> ...]
Environment: R (18), NVAL (all eligible windows), DRAWS (8), DEV (cuda).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from lewm_fm import CKPT, FS, LeWMFM, make_data, recalib_bn
from train import ridge_fit, ridge_pred, to_img


BATCH = 64
PROBE_WINDOWS = 4096
POSITION_METRICS = ("agent", "block")


def eligible_starts(data, length, cap):
    starts = data.val_starts
    end = starts + FS * length
    episodes = data.ep_idx
    valid = end < len(episodes)
    starts, end = starts[valid], end[valid]
    starts = starts[episodes[starts] == episodes[end]]
    if not len(starts):
        raise ValueError("No eligible held-out windows")
    if cap is not None and cap < len(starts):
        starts = np.random.RandomState(3).choice(starts, cap, replace=False)
    return np.sort(starts)


@torch.no_grad()
def run(out_dir, name, horizon, cap, draws, device):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    args = ck["args"]
    data = make_data(args.get("data", "pusht"), args["H"])
    model = LeWMFM(args["enc"], args["pred"], H=args["H"], K_enc=args["K_enc"], K_pred=1,
                   A=getattr(data, "A", 2), head=args.get("flow_head", "mlp"),
                   share=not args.get("unshared", False), df=args.get("df", False),
                   shortcut=args.get("shortcut", False), pred_direct=args.get("pred_direct", False),
                   flow_depth=args.get("flow_depth", 4)).to(device)
    model.load_state_dict(ck["model"])
    del ck
    model.enc_zero = args.get("enc_zero", False)
    model.tau_ctx = 1.0
    recalib_bn(model, data, device, bs=32, n_batches=64)
    model.eval()

    history, dim = model.H, model.D
    length = history - 1 + horizon
    starts = eligible_starts(data, length, cap)
    episodes = data.ep_idx[starts]
    n_windows = len(starts)
    n_draws = 1 if model.pred_kind == "det" else draws
    encode_rng = torch.Generator(device=device).manual_seed(2)
    draw_rngs = [torch.Generator(device=device).manual_seed(100 + d) for d in range(n_draws)]

    def encode(pixels):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            noise = torch.randn(len(pixels), dim, device=device, generator=encode_rng)
            return model.encode(to_img(pixels, device), noise).float()

    # Fit the position probe using only frames from training episodes.
    probe_starts = np.random.RandomState(0).choice(data.train_starts, PROBE_WINDOWS, replace=False)
    probe_latents, probe_states = [], []
    for i in range(0, len(probe_starts), BATCH):
        pixels, _, states = data.get(probe_starts[i:i + BATCH], P=0)
        probe_latents.append(encode(pixels[:, 0]))
        probe_states.append(states[:, 0, :4])
    probe = ridge_fit(torch.cat(probe_latents), torch.cat(probe_states).float().to(device))
    if os.environ.get("PROBE_KIND", "linear") == "rbf":
        # nonlinear readout (user: compare the full position content of the latents): RBF kernel ridge on standardised
        # latents, same training frames; replaces the linear probe for every decoded quantity below
        from sklearn.kernel_ridge import KernelRidge
        Xp = torch.cat(probe_latents).double().cpu().numpy(); mu_p, sd_p = Xp.mean(0), Xp.std(0) + 1e-6
        krr = KernelRidge(kernel="rbf", alpha=1.0, gamma=1.0 / Xp.shape[1]).fit((Xp - mu_p) / sd_p,
                                                                             torch.cat(probe_states).double().cpu().numpy())

        def decode(x):
            out = krr.predict((x.double().cpu().numpy() - mu_p) / sd_p)
            return torch.as_tensor(out, dtype=torch.float32, device=x.device)
    else:
        decode = lambda x: ridge_pred(probe, x)
    scale = torch.as_tensor(data.state_scale[:4], device=device)

    result = dict(window_start=starts, episode_id=episodes, h=np.arange(1, horizon + 1), n_draws=n_draws,
                  nval_cap=-1 if cap is None else cap)
    for key in ("lat_err", "agent_err", "block_err"):
        result[key] = np.empty((n_draws, n_windows, horizon), dtype=np.float32)
    for entity in POSITION_METRICS:
        for ref in ("floor", "copy"):
            result[f"{entity}_{ref}"] = np.empty((n_windows, horizon), dtype=np.float32)
    result["block_displacement_true"] = np.empty(n_windows, dtype=np.float32)
    result["block_displacement_pred"] = np.empty((n_draws, n_windows), dtype=np.float32)

    latent_sum = np.zeros(dim, dtype=np.float64)
    latent_sq_sum = 0.0
    latent_copy_sum = np.zeros(horizon, dtype=np.float64)

    for i in range(0, n_windows, BATCH):
        batch = starts[i:i + BATCH]
        rows = slice(i, i + len(batch))
        # Encode a repeated frame once per batch for deterministic encoders.
        pixels, actions, states = data.get(batch, P=length)
        if model.enc_kind == "det" or model.enc_zero:
            frame_ids = batch[:, None] + FS * np.arange(length + 1)
            unique, inverse = np.unique(frame_ids, return_inverse=True)
            features = torch.cat([
                encode(torch.from_numpy(data.pix[unique[j:j + BATCH]]))
                for j in range(0, len(unique), BATCH)
            ])
            z = features[torch.as_tensor(inverse.reshape(-1), device=device)].view(len(batch), length + 1, dim)
        else:
            z = torch.cat([encode(chunk) for chunk in pixels.flatten(0, 1).split(BATCH)])
            z = z.view(len(batch), length + 1, dim)
        del pixels
        actions = actions.to(device)
        positions = states[:, :, :4].float().to(device)
        observed_pos = positions[:, history - 1:history]
        true_pos = positions[:, history:]
        target = z[:, history:]
        flat = target.reshape(-1, dim).double()
        latent_sum += flat.sum(0).cpu().numpy()
        latent_sq_sum += flat.square().sum().item()
        latent_copy_sum += (z[:, history - 1:history] - target).square().sum((0, 2)).cpu().numpy()

        decoded_true = decode(target.flatten(0, 1)).view(len(batch), horizon, 4)
        for j, entity in enumerate(POSITION_METRICS):
            xy = slice(2 * j, 2 * j + 2)
            result[f"{entity}_floor"][rows] = ((decoded_true - true_pos) * scale)[..., xy].norm(dim=-1).cpu().numpy()
            result[f"{entity}_copy"][rows] = ((observed_pos - true_pos) * scale)[..., xy].norm(dim=-1).cpu().numpy()
        result["block_displacement_true"][rows] = (
            ((true_pos[:, -1] - observed_pos[:, 0]) * scale)[:, 2:4].norm(dim=-1).cpu().numpy()
        )

        for draw, rng in enumerate(draw_rngs):
            window = z[:, :history]
            predicted_steps = []
            for step in range(horizon):
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    noise = torch.randn(len(batch), history, dim, device=device, generator=rng)
                    pred = model.predict(window, actions[:, step:step + history], noise).float()[:, -1]
                predicted_steps.append(pred)
                window = torch.cat([window[:, 1:], pred[:, None]], dim=1)
            predicted = torch.stack(predicted_steps, dim=1)
            result["lat_err"][draw, rows] = (predicted - target).square().sum(-1).cpu().numpy()
            decoded = decode(predicted.flatten(0, 1)).view(len(batch), horizon, 4)
            errors = (decoded - true_pos) * scale
            for j, entity in enumerate(POSITION_METRICS):
                result[f"{entity}_err"][draw, rows] = errors[..., 2 * j:2 * j + 2].norm(dim=-1).cpu().numpy()
            result["block_displacement_pred"][draw, rows] = (
                ((decoded[:, -1] - observed_pos[:, 0]) * scale)[:, 2:4].norm(dim=-1).cpu().numpy()
            )

    count = n_windows * horizon
    latent_var = latent_sq_sum / count - np.square(latent_sum / count).sum()
    if not np.isfinite(latent_var) or latent_var <= 0:
        raise ValueError(f"{name} has invalid latent variance {latent_var}")
    result["latent_var"] = latent_var
    copy_ratio = np.divide(result["lat_err"].mean(0).sum(0), latent_copy_sum,
                           out=np.full(horizon, np.nan), where=latent_copy_sum > 0)
    result["lat_err"] /= latent_var
    output = Path(out_dir) / f"longroll_{name}.npz"
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **result)
    temporary.replace(output)

    steps = np.array(sorted({1, min(5, horizon), min(10, horizon), horizon}))
    _, groups, counts = np.unique(episodes, return_inverse=True, return_counts=True)

    def summary(values):
        weighted = np.average(values, axis=0, weights=1 / counts[groups]) if values.ndim == 2 else values
        return " ".join(f"{value:.2f}" for value in weighted[steps - 1])

    print(f"{name} windows={n_windows} episodes={len(counts)} cap={cap if cap is not None else 'all'} draws={n_draws} "
          f"| h={','.join(map(str, steps))} | latent {summary(result['lat_err'].mean(0))} "
          f"| copy ratio {summary(copy_ratio)} | block {summary(result['block_err'].mean(0))} "
          f"(floor {summary(result['block_floor'])}, copy {summary(result['block_copy'])}) "
          f"| agent {summary(result['agent_err'].mean(0))} (copy {summary(result['agent_copy'])})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    horizon = int(os.environ.get("R", 18))
    cap = int(os.environ["NVAL"]) if "NVAL" in os.environ else None
    draws = int(os.environ.get("DRAWS", 8))
    device = os.environ.get("DEV", "cuda")
    if horizon < 1 or (cap is not None and cap < 1) or draws < 1:
        sys.exit("R, NVAL, and DRAWS must be positive")
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        run(sys.argv[1], name, horizon, cap, draws, device)
