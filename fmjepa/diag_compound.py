"""Reviewer control for the exploitation analysis (is it COMPOUNDING error?). Same episodes / protocol as diag_pexploit.py.
For CEM's plan and for the dataset's own actions (5 blocks), execute open-loop in the simulator, re-encoding the frame after
every block (true latents z_1..z_5). Then per step h compare with the model's prediction made two ways:
  AR  : autoregressive rollout from the 3-frame history (the planner's view),
  TF  : one-step prediction from the TRUE history (simulator-refreshed latents up to h-1).
Report per-h squared error (and the optimism pred-vs-true goal distance at h). If CEM's TF errors are as small as the dataset
actions' while its AR errors blow up -> compounding; if its TF errors are already large -> per-step out-of-distribution.
usage: diag_compound.py <run> [...]  env: N (30), K (1)"""
import os
import sys

import numpy as np
import torch
import gymnasium as gym
import stable_worldmodel  # noqa: F401

from lewm_fm import CKPT
from plan_ogb import load_planner
import plan_pusht as PP
from plan_pusht import GOAL, HZN, cem, margin, render112, rollout_cost
from train import CACHE, FS, to_img


@torch.no_grad()
def run(name, n_ep=int(os.environ.get("N", 20)), K=int(os.environ.get("K", 1)), seed=42, dev="cuda"):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    model, data = load_planner(ck, K, seed, dev)
    model = model.to(dev).eval()
    H = a["H"]
    meta = np.load(CACHE / "meta.npz")
    act_raw = np.nan_to_num(meta["action"].astype(np.float32))
    mu, sd = act_raw.mean(0), act_raw.std(0) + 1e-6
    lo = torch.tensor(np.tile((-1 - mu) / sd, FS), device=dev, dtype=torch.float32)
    hi = torch.tensor(np.tile((1 - mu) / sd, FS), device=dev, dtype=torch.float32)
    st_all = np.concatenate([meta["pos_agent"], meta["block_pose"], meta["vel_agent"]], 1).astype(np.float64)
    off, ln = meta["ep_offset"], meta["ep_len"]
    env = gym.make("swm/PushT-v1"); env.reset(seed=seed); u = env.unwrapped
    rng = np.random.RandomState(seed)
    # held-out start/goal episodes (the 50 excluded from model training), as plan_pusht.py --split heldout; SPLIT=all = pre-26-Nov
    eps = np.random.RandomState(0).permutation(len(off))[:50] if os.environ.get("SPLIT", "heldout") == "heldout" else np.arange(len(off))
    gen = torch.Generator(device=dev).manual_seed(seed)
    enc = lambda pix_u8: model.encode({"pixels": to_img(pix_u8, dev)[:, None]})["emb"][:, 0].float()
    pre = 2 * FS
    rows = []

    def execute_traj(t, plan_n):  # open-loop from the dataset state; true latent after every block
        u.block.velocity, u.block.angular_velocity = (0, 0), 0  # _set_state does not reset the block's motion
        u._set_state(st_all[t])
        zs = []
        for blk_i in range(HZN):
            blk = (plan_n[blk_i].view(FS, 2).cpu().numpy() * sd + mu).clip(-1, 1)
            for a_ in blk:
                env.step(a_)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zs.append(enc(render112(u))[0])
        return torch.stack(zs)  # (HZN, D)

    def tf_preds(zh, ah, plan_n, ztrue):  # one-step predictions from the TRUE (refreshed) history
        out = []
        emb = zh
        acts = torch.cat([ah, plan_n], 0)
        for i in range(HZN):
            T = emb.shape[0]
            a_win = acts[T - min(T, H):T][None]
            e_win = emb[-min(T, H):][None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(model.predict(e_win, model.action_encoder(a_win)).float()[0, -1])
            emb = torch.cat([emb, ztrue[i:i + 1]], 0)
        return torch.stack(out)

    while len(rows) < n_ep:
        e = int(eps[rng.randint(len(eps))])
        o, L = int(off[e]), int(ln[e])
        if L - GOAL - 1 - pre <= 0:
            continue
        t = o + pre + rng.randint(0, L - GOAL - 1 - pre)
        gs = st_all[t + GOAL]
        if margin(st_all[t], gs)[1]:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zg = enc(torch.from_numpy(np.ascontiguousarray(data.pix[t + GOAL:t + GOAL + 1])))[0]
            hidx = [t - FS * k for k in range(2, -1, -1)]
            zh = enc(torch.from_numpy(np.stack([np.asarray(data.pix[i]) for i in hidx])))
        ah = torch.from_numpy(np.stack([((act_raw[i:i + FS] - mu) / sd).reshape(-1) for i in hidx[:-1]])).to(dev).float()
        expert = torch.from_numpy(np.stack([((act_raw[t + FS * b:t + FS * (b + 1)] - mu) / sd).reshape(-1) for b in range(HZN)])).to(dev).float()
        expert = torch.maximum(torch.minimum(expert, hi), lo)
        plan = cem(model, zh, ah, zg, H, lo, hi, gen)
        rec = []
        for seq in (plan, expert):
            zt = execute_traj(t, seq)
            _, ar = rollout_cost(model, zh, ah, seq[None], zg, H)
            ar = ar[0]
            tf = tf_preds(zh, ah, seq, zt)
            rec.append(((ar - zt).pow(2).sum(-1).cpu().numpy(), (tf - zt).pow(2).sum(-1).cpu().numpy(),
                        (ar - zg).pow(2).sum(-1).cpu().numpy(), (zt - zg).pow(2).sum(-1).cpu().numpy()))
        rows.append(rec)
    r = np.array(rows)  # (n, 2 [cem, data], 4 [ar_err, tf_err, pred_goal, true_goal], HZN)
    if os.environ.get("DUMP"):
        np.savez(os.environ["DUMP"] + f"_{name}_K{K}.npz", r=r)
    for j, lab in ((0, "CEM plan"), (1, "dataset actions")):
        med = np.median(r[:, j], axis=0)
        print(f"{name:22s} K{K} {lab:16s} AR err h1..5 " + " ".join(f"{v:7.1f}" for v in med[0]) +
              " | TF err " + " ".join(f"{v:7.1f}" for v in med[1]) +
              " | pred goal " + " ".join(f"{v:6.1f}" for v in med[2]) + " | true goal " + " ".join(f"{v:6.1f}" for v in med[3]), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
