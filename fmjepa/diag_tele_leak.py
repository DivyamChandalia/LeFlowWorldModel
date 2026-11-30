"""Reviewer checks on the teleport branching result (CPU only; same windows as diag_teleport.py).
A1 leakage: within the action chunk that spans the jump, actions after the jump were chosen by the data policy after it
landed. Do they reveal the exit? (jump sub-step; CV logistic regression action-chunk -> exit; how often model samples
pick the TRUE exit vs 1/3).
A2 branching: per-window exit coverage, predicted vs true exit mass, valid fraction vs radius, chance level (marginal
landing positions of random frames) and ceiling (probe on true landing latents, from the dump's xy_true field if any)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from ogb_data import OGBData, NAMES
from train import FS

EXITS = np.array([[0.0, 20.0], [24.0, 0.0], [36.0, 20.0]])
H = 3
data = OGBData(H, NAMES["teleport"])
q = data.qpos[:, :2]
vs = data.val_starts
a0, a1 = vs + FS * (H - 1), vs + FS * H
ok = a1 < len(q); vs, a0, a1 = vs[ok], a0[ok], a1[ok]
jumpw = np.array([np.any(np.linalg.norm(q[s + 1:e + 1] - q[s:e], axis=1) > 2) for s, e in zip(a0, a1)])
same_ep = data.ep_idx[np.minimum(a1, len(q) - 1)] == data.ep_idx[vs]
sel = jumpw & same_ep
tele, A0, A1 = vs[sel], a0[sel], a1[sel]
print("teleport windows", len(tele))
jidx = np.array([int(np.argmax(np.linalg.norm(q[s + 1:e + 1] - q[s:e], axis=1) > 2)) for s, e in zip(A0, A1)])
exit_true = np.linalg.norm(q[A1][:, None] - EXITS[None], axis=-1).argmin(1)
print("jump sub-step (0..4) histogram:", np.bincount(jidx, minlength=FS), "-> windows with post-jump actions in the chunk:",
      f"{np.mean(jidx < FS - 1):.2f}")
print("true exit counts A,B,C:", np.bincount(exit_true, minlength=3))
act = data.act  # normalised raw actions (per simulator step)
X = np.stack([act[s:e].reshape(-1) for s, e in zip(A0, A1)])
Xpre = np.stack([np.concatenate([act[s:s + j + 1].reshape(-1), np.zeros(2 * (FS - j - 1))]) for s, j in zip(A0, jidx)])
for tag, Z in (("whole chunk", X), ("pre-jump actions only", Xpre)):
    acc = cross_val_score(LogisticRegression(max_iter=2000), Z, exit_true, cv=5).mean()
    print(f"CV accuracy action chunk ({tag}) -> exit: {acc:.2f}  (majority {np.bincount(exit_true).max() / len(exit_true):.2f})")
for f, name in (("runs/tele_samples_T58_K8.npz", "seq-flow K=8"), ("runs/tele_samples_T58_K8_masked.npz", "seq-flow K=8, post-jump actions masked"),
                ("runs/tele_samples_T58_K16_fixed.npz", "seq-flow K=16"), ("runs/tele_samples_T58_K16_masked_fixed.npz", "seq-flow K=16, post-jump actions masked"),
                ("runs/tele_samples_T58_s1_masked.npz", "seq-flow seed 1 K=16, masked"), ("runs/tele_samples_TR_lewm037_fixed.npz", "LeWM")):
    d = np.load(f); xy = d["xy"]  # (n_s, B, 2)
    dist = np.linalg.norm(xy[..., None, :] - EXITS[None, None], axis=-1); near, which = dist.min(-1), dist.argmin(-1)
    print(f"\n== {name}: n_s {xy.shape[0]}, windows {xy.shape[1]}")
    for R in (1.0, 2.0, 3.0, 4.0):
        print(f"  valid@{R}: {np.mean(near < R):.2f}", end="")
    print()
    valid = near < 2.0
    n_exits = np.array([len(set(which[valid[:, b], b].tolist())) for b in range(xy.shape[1])])
    print("  windows by #distinct exits hit (0,1,2,3):", np.bincount(n_exits, minlength=4), f"(frac >=2: {np.mean(n_exits >= 2):.2f})")
    mass = np.array([np.mean(valid & (which == k)) for k in range(3)])
    print("  predicted exit mass A,B,C (of all samples):", np.round(mass, 3), "| true landing share:", np.round(np.bincount(exit_true, minlength=3) / len(exit_true), 3))
    if len(exit_true) == xy.shape[1]:
        hit_true = np.mean([np.mean(valid[:, b] & (which[:, b] == exit_true[b])) / max(np.mean(valid[:, b]), 1e-9) for b in range(xy.shape[1]) if valid[:, b].any()])
        print(f"  among valid samples, share at the window's TRUE exit: {hit_true:.2f} (no leakage ~ true marginal share)")
    if "xy_true" in d.files:
        nt = np.linalg.norm(d["xy_true"][:, None] - EXITS[None], axis=-1).min(-1)
        print(f"  ceiling: probe on TRUE landing latents valid@2 {np.mean(nt < 2):.2f}")
rng = np.random.RandomState(0); fr = rng.choice(len(q), 20000, replace=False)
print(f"\nchance: random frames' positions valid@2 {np.mean(np.linalg.norm(q[fr][:, None] - EXITS[None], axis=-1).min(-1) < 2):.3f}")
