"""What the agent sees in imagination: a pixel decoder on each frozen encoder, and the imagination GIFs with the real
and the imagined camera view under each model's maze (the user, 2026-12-08: "train a decoder head on the frozen encoders
and then add that below the maze to show what the agent sees in imagination"; "for flow models we should pick the
imagination closest to the real ball"; "show 1 only"; "train this on a 2080ti").

decoder  one per encoder of fmjepa/teleport_gif.py's models (LeWM TA5_lewm_lam0.13, seq-flow / DF seq-flow
         TA5_*_lam0.16): latent (192) -> 64x64 RGB frame, a small convolutional decoder (linear to 4x4x256, four
         upsample + conv stages) trained with L1 + MSE on N_DEC training frames encoded by the frozen encoder (frames
         read in 8 evenly spaced contiguous blocks of the training file, training windows only); held-out error on
         N_VAL validation frames, against predicting the mean frame. The corrected models (_ftdA) keep their encoder
         frozen; the job checks that their latents match the offline encoder's (else trains their own decoder).
views    the clips, actions and rollouts of fmjepa/teleport_gif.py (same rule and seeds, K = 4; M_VIEW = 16 samples, LeWM's
         single prediction), now keeping the imagined latents. The real view is the episode replayed in the simulator and
         rendered as the training frames (shown once); the imagined view decodes the model's latent at each decision. LeWM:
         its one future. Flow models: three samples, one per teleporter exit (a sample's exit: where its jump near the
         true teleport lands, or where it is right after it if it does not jump; landing()), the true exit on top (its sample closest to the true path),
         numbered as in the maze (pick_views).
outputs  paper/figs/v2/teleport/imagination_views4b{,_ft}.gif (an early-teleport clip, then OGBench's clips; offline / fine-tuned,
         the README's is _ft),
         decoder_check.png (held-out frames and their reconstructions), OUT/view.json (decoder metrics, chosen samples),
         decoders in $FMJEPA_CKPT/decoder_<spec>.pt.
SMOKE=1: tiny sizes, outputs under OUT.
usage: teleport_view.py OUT"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("AC_COMPILE", "0")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import probe_eval_teleport as pe  # noqa: E402
import teleport_ac as ac  # noqa: E402
import teleport_drift as td  # noqa: E402
import teleport_env as te  # noqa: E402
import teleport_gif as tg  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from train import to_img  # noqa: E402

REPO = ROOT.parent
DEV, AMP, H, SMOKE = ac.DEV, ac.AMP, ac.H, ac.SMOKE
N_DEC = 8 * (1000 if SMOKE else 37500)
N_VAL = 200 if SMOKE else 2000
STEPS = 200 if SMOKE else 25000
BS, LR = 256, 1e-3
CKPT = Path(os.environ.get("FMJEPA_CKPT", Path.home() / ".stable_worldmodel/fmjepa_ckpt"))


class Decoder(nn.Module):
    def __init__(self, d, w=256):
        super().__init__()
        self.fc = nn.Linear(d, w * 16)
        ch = (w, 256, 128, 64, 32)  # 4 -> 8 -> 16 -> 32 -> 64 px
        layers = []
        for ci, co in zip(ch[:-1], ch[1:]):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co),
                       nn.SiLU(), nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU()]
        self.net = nn.Sequential(*layers)
        self.out = nn.Conv2d(ch[-1], 3, 3, padding=1)
        self.w = w

    def forward(self, z):
        return torch.sigmoid(self.out(self.net(self.fc(z).view(-1, self.w, 4, 4))))


def read_frames(data):
    """training frames (8 evenly spaced contiguous blocks, training windows only) and validation frames, uint8"""
    px = data._h5()["pixels"]
    n, L = px.shape[0], N_DEC // 8
    keep = np.zeros(n, bool)
    keep[data.train_starts] = True
    tr = []
    for o in np.linspace(0, n - L, 8).astype(int):
        tr.append(px[o:o + L][keep[o:o + L]])
    vrows = data.val_starts[np.linspace(0, len(data.val_starts) - 1, N_VAL).astype(int)]
    va = np.stack([px[int(r)] for r in vrows])
    return np.concatenate(tr), va


@torch.no_grad()
def encode(wm, frames, bs=1024):
    out = []
    for i in range(0, len(frames), bs):
        fr = torch.from_numpy(frames[i:i + bs]).to(DEV).permute(0, 3, 1, 2)
        with torch.autocast(**AMP):
            out.append(wm.encode(to_img(fr, DEV, size=112)).float())
    return torch.cat(out)


def train_decoder(name, z, frames, zv, fv):
    torch.manual_seed(0)
    dec = Decoder(z.shape[1]).to(DEV)
    opt = torch.optim.AdamW(dec.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(s, STEPS) / STEPS)))
    fr = torch.from_numpy(frames)
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for s in range(STEPS):
        idx = torch.randint(len(z), (BS,), generator=g)
        tgt = fr[idx].to(DEV).permute(0, 3, 1, 2).float() / 255
        pred = dec(z[idx.to(DEV)])
        loss = F.l1_loss(pred, tgt) + F.mse_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if s % 2500 == 0 or s == STEPS - 1:
            print(f"[decoder {name}] step {s} loss {loss.item():.4f} | {time.time() - t0:.0f}s", flush=True)
    dec.eval()
    with torch.no_grad():
        tv = torch.from_numpy(fv).to(DEV).permute(0, 3, 1, 2).float() / 255
        rec = torch.cat([dec(zv[i:i + 512]) for i in range(0, len(zv), 512)])
        mse = F.mse_loss(rec, tv).item()
        mean_mse = F.mse_loss(tv.mean(0, keepdim=True).expand_as(tv), tv).item()
    m = {"train_frames": len(z), "steps": STEPS, "val_frames": len(zv), "val_mse": mse,
         "val_psnr": float(10 * np.log10(1 / mse)), "mean_frame_mse": mean_mse, "sec": time.time() - t0}
    print(f"[decoder {name}] held-out MSE {mse:.5f} (PSNR {m['val_psnr']:.1f} dB) vs mean frame {mean_mse:.5f}", flush=True)
    return dec, m, (rec[:8].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)


@torch.no_grad()
def rollout(wm, probe, z0, A, n_s, T):
    """as teleport_gif.rollout, also returning the imagined latents: positions (n_s, T, 2), latents (n_s, T, D)"""
    zh = z0.repeat_interleave(n_s, 0)
    At = torch.from_numpy(A.astype(np.float32)).to(DEV).repeat_interleave(n_s, 0)
    gen = torch.Generator(device=DEV).manual_seed(tg.SEED)
    P, Z = [], []
    for h in range(T):
        noise = torch.randn(len(zh), H, zh.shape[-1], device=DEV, generator=gen)
        with torch.autocast(**AMP):
            zn = wm.step(zh, At[:, h:h + H], noise).float()
        P.append(probe(zn).cpu().numpy())
        Z.append(zn)
        zh = torch.cat([zh[:, 1:], zn[:, None]], 1)
    return np.stack(P, 1).astype(np.float64), torch.stack(Z, 1)


@torch.no_grad()
def decode(dec, z):
    return (dec(z).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)


EXIT_NAME = ("sealed trap", "exit (6,1)", "exit (6,10)")
WIN = 3  # decisions around the true teleport in which a sample's jump counts as its teleport
M_VIEW = int(os.environ.get("VIEW_M", 2 if SMOKE else 16))  # flow samples per clip: enough to land on every exit
EARLY_TELE, EARLY_AFTER, EARLY_SEED = 5, 30, 7  # the early-teleport clip: teleport within 5 decisions, then 30 shown
EARLY_CANDIDATES = 2 if SMOKE else 8  # early clips imagined; the one with clean samples on the most exits is shown


def second_teleport(env, u, seed, s_ij, g_ij, acts, first):
    """True if the oracle's actions after the teleport, replayed in the simulator from any of the three exits, lead into a
    teleporter again (an exit next to a teleporter can send the agent through it a second time): a sample landing on
    that exit would then show two outcomes in one view"""
    for e in range(3):
        np.random.seed(seed)
        env.reset(seed=seed, options=dict(task_info=dict(init_ij=s_ij, goal_ij=g_ij)))
        done = False
        for a in acts[:first + 1]:  # up to and including the true teleport
            for _ in range(te.REPEAT):
                _, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    done = True
                    break
            if done:
                break
        u.set_xy(te.EXIT_XY[e].copy())
        for a in acts[first + 1:]:
            for _ in range(te.REPEAT):
                x0 = u.get_xy().copy()
                _, _, term, trunc, _ = env.step(a)
                if np.linalg.norm(u.get_xy() - x0) > 2.0:
                    return True
                if term or trunc:
                    break
            if term or trunc:
                break
    return False


def find_early_clips(n_cand=EARLY_CANDIDATES):
    """candidates for the first GIF clip (the user, 2026-12-09: "add a sample where the teleport happens early on so
    that the distinct possibilities are more pronounced"; then: one clean view per exit): (start, goal) cell pairs in a
    fixed order (seed EARLY_SEED), the start one or two cells from a teleporter that lies more than 6 units from every
    exit (so every landing is a long, unambiguous jump), any open goal; an episode of OGBench's teleport-taking oracle
    (as teleport_gif.find_clips: unit vector to the BFS subgoal, each action held 5 env steps, OGBench's start noise
    and exit from the episode seed) qualifies if it teleports exactly once within its first EARLY_TELE decisions, onto
    an open exit, and goes on for at least 20 decisions (shown up to EARLY_AFTER after the teleport, or to the goal),
    and its shown actions after the teleport lead into no teleporter from any exit (second_teleport). The first
    n_cand qualifying episodes are returned; main() keeps the one whose imagined samples land cleanly on the most exits"""
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    env = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=te.MAX_STEPS)
    u = env.unwrapped
    maze = u.maze_map.copy()
    cells = [(i, j) for i in range(maze.shape[0]) for j in range(maze.shape[1])
             if maze[i, j] == 0 and (i, j) != tuple(te.SEALED_IJ) and (i, j) not in te.TELE_IN_IJ]
    far = [t for t in te.TELE_IN_IJ if np.linalg.norm(te.EXIT_XY - te.ij_to_xy(t)[None], axis=1).min() > 6.0]
    near = [c for c in cells if any(1 <= abs(c[0] - t[0]) + abs(c[1] - t[1]) <= 2 for t in far)]
    rng = np.random.default_rng(EARLY_SEED)
    out = []
    for attempt in range(20000):
        s_ij, g_ij = near[rng.integers(len(near))], cells[rng.integers(len(cells))]
        seed = 400000 + attempt
        np.random.seed(seed)
        env.reset(seed=seed, options=dict(task_info=dict(init_ij=s_ij, goal_ij=g_ij)))
        start, goal = u.get_xy().copy(), np.asarray(u.cur_goal_xy, np.float64).copy()
        acts, P, tele = [], [], []  # tele: (decision, exit, distance of the entrance to the nearest exit)
        for k in range(tg.T_MAX):
            if (not tele and k >= EARLY_TELE) or (tele and k > tele[0][0] + EARLY_AFTER):
                break  # decided: no early teleport, or the shown window is complete
            a = te.oracle_action(maze, u.get_xy(), goal)
            done = False
            for _ in range(te.REPEAT):
                x0 = u.get_xy().copy()
                _, _, term, trunc, _ = env.step(a)
                if np.linalg.norm(u.get_xy() - x0) > 2.0:
                    tele.append((k, int(np.linalg.norm(te.EXIT_XY - u.get_xy()[None], axis=1).argmin()),
                                 float(np.linalg.norm(te.EXIT_XY - x0[None], axis=1).min())))
                if term or trunc:
                    done = True
                    break
            acts.append(np.asarray(a, np.float64))
            P.append(u.get_xy().copy())
            if done:
                break
        if not tele or tele[0][0] >= EARLY_TELE or tele[0][1] == 0 or tele[0][2] <= 6.0:
            continue
        first, exit_ = tele[0][:2]
        end = min(len(P), first + 1 + EARLY_AFTER)
        if end - first - 1 < 20 or any(t_[0] < end for t_ in tele[1:]):
            continue
        acts, P = acts[:end], P[:end]
        if second_teleport(env, u, seed, s_ij, g_ij, acts, first):
            continue
        out.append({"task": (tuple(int(x) for x in s_ij), tuple(int(x) for x in g_ij)), "seed": int(seed),
                    "start": start, "goal": goal, "acts": np.array(acts), "truth": np.array(P), "exit": exit_,
                    "maze": np.asarray(maze), "tried": attempt + 1, "early": True,
                    "label": f"start {tuple(s_ij)}, goal {tuple(g_ij)}: teleport at decision {first + 1}"})
        if len(out) == n_cand:
            break
    if not out:
        raise SystemExit("no episode passes the early-teleport rule")
    return out


def trim_still(c, radius=1.5):
    """end a clip where the true path stops making progress (the user, 2026-12-09: "frame 11 to 35 can be cut, it's
    just the ball oscillating"): at the first decision from which every later true position stays within `radius`
    units; truncates the true path, the real frames and every sample's positions and decoded frames"""
    P = c["truth"]
    end = len(P)
    for k in range(len(P)):
        if np.linalg.norm(P[k:] - P[k][None], axis=1).max() <= radius:
            end = k + 1
            break
    if end >= len(P):
        return
    c["truth"], c["real"] = P[:end], c["real"][:end + 1]
    for suf, d in c["samples"].items():
        for lab in d:
            d[lab] = d[lab][:, :end]
            c["all_views"][suf][lab] = [v[:end + 1] for v in c["all_views"][suf][lab]]
    print(f"{c['label']}: trimmed to {end} decisions (the true path is still after that)", flush=True)


def landing(P, start, truth):
    """each sample's exit at the true teleport. A sample that jumps (a step > JUMP) within WIN decisions of the true
    jump: the exit nearest to where that jump lands (a sample may jump a decision late, while still next to the
    teleporter). A sample that does not: the exit it is at right after the true jump (an exit next to the teleporter is
    a short step away). None if not within 2.5 units of an exit."""
    tr = np.concatenate([start[None], truth], 0)
    kt = int(np.flatnonzero(np.linalg.norm(np.diff(tr, axis=0), axis=1) > tg.JUMP)[0])
    Pf = np.concatenate([np.repeat(start[None, None], len(P), 0), P], 1)
    d = np.linalg.norm(np.diff(Pf, axis=1), axis=-1)
    lo, hi = max(0, kt - WIN), min(d.shape[1], kt + WIN + 1)
    out = []
    for s in range(len(P)):
        k = lo + int(d[s, lo:hi].argmax())
        q = Pf[s, k + 1] if d[s, k] > tg.JUMP else Pf[s, min(kt + 1, Pf.shape[1] - 1)]
        dist = np.linalg.norm(te.EXIT_XY - q[None], axis=1)
        out.append(int(dist.argmin()) if dist.min() <= 2.5 else None)
    return out


def pick_views(P, start, true_exit, truth):
    """samples to show: [(sample, exit)]. LeWM (one sample): itself. Flow models: at most one per teleporter exit, only
    samples whose imagined path jumps at most once (a second, spurious leap would show two outcomes in one view; zero
    jumps: the short hop to the exit next to a teleporter), the true exit first (its sample closest to the true path),
    then the other exits (each its sample closest to the true path); an exit with no such sample is not shown"""
    land = landing(P, start, truth)
    if len(P) == 1:
        return [(0, land[0])]
    md = np.linalg.norm(P - truth[None], axis=-1).mean(1)
    Pf = np.concatenate([np.repeat(start[None, None], len(P), 0), P], 1)
    n_jumps = (np.linalg.norm(np.diff(Pf, axis=1), axis=-1) > tg.JUMP).sum(1)
    clean = [s_ for s_ in np.argsort(md) if n_jumps[s_] <= 1 and land[s_] is not None]
    out = []
    for e in [true_exit] + [x for x in range(3) if x != true_exit]:
        cand = [s_ for s_ in clean if land[s_] == e]
        if cand:
            out.append((int(cand[0]), e))
    return out


def make_gif(clips, suf, models, path, INK, plt):
    """one compact row: the real view with the legend under it, then each model's maze with its imagined views stacked
    beside it (LeWM: its one future; flow models: one sample per teleporter exit, the true exit on top, numbered and
    drawn bold in the maze, the other samples faint); one status line; the clips one after another, then the GIF loops"""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    hold, n = 15, len(clips)
    mz = clips[0]["maze"]
    asp = mz.shape[0] / mz.shape[1]  # maze height / width
    unit = 1.0
    fig = plt.figure(figsize=(unit * (1.15 + 3 * len(models)), unit * (3 * asp + 1.25) + 0.35))
    # top row: the legend, then each model's maze; bottom row: every camera view at one size, side by side (the real
    # view, then each model's imagined views under its maze), so all can be compared in one glance
    gs = fig.add_gridspec(2, 1 + len(models), width_ratios=[1.15] + [3.0] * len(models),
                          height_ratios=[3 * asp, 1.25], left=0.004, right=0.996, top=0.855, bottom=0.01,
                          wspace=0.06, hspace=0.12)
    ax_leg = fig.add_subplot(gs[0, 0])
    ax_leg.axis("off")
    ax_real = fig.add_subplot(gs[1, 0])
    axm, axv = [], []
    for k in range(len(models)):
        axm.append(fig.add_subplot(gs[0, 1 + k]))
        sub = gs[1, 1 + k].subgridspec(1, 3, wspace=0.08)
        axv.append([fig.add_subplot(sub[r]) for r in range(3)])
    hs = [Line2D([], [], color=INK, lw=1.6), Line2D([], [], color="#888", lw=1.6),
          Line2D([], [], color="#888", lw=0.9, alpha=0.4),
          Line2D([], [], color="#888", ls=(0, (1, 1.6)), marker="o", ms=4, mfc="none", markevery=[-1]),
          Line2D([], [], color=tg.GOAL_COL, marker="*", ls="", ms=7, mec=INK, mew=0.5),
          Line2D([], [], color="#8A5CC7", ls="--"), Line2D([], [], color="#8A5CC7", marker="o", ls="", alpha=0.4),
          Line2D([], [], color="#C0392B", marker="o", ls="", alpha=0.4)]
    ax_leg.legend(hs, ["true path", "shown samples (1-3)", "other samples", "jump, lands at ring", "goal", "teleporter",
                       "open exit", "sealed trap"], loc="upper left", fontsize=6, frameon=False, handlelength=1.6,
                  borderaxespad=0.1, labelspacing=0.5)
    st = {"ci": None, "ups": None}
    short = {"LeWM": "LeWM", "seq-flow K=4": "seq-flow", "DF seq-flow K=4": "DF seq-flow"}

    def thumb(ax_, im, ttl, col, lw):
        ax_.cla()
        ax_.set_visible(True)
        h_ = ax_.imshow(im[0], interpolation="bilinear")
        ax_.set_xticks([])
        ax_.set_yticks([])
        ax_.grid(False)
        for sp in ax_.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(col)
            sp.set_linewidth(lw)
        ax_.set_title(ttl, fontsize=6.3, color=col, pad=1.5)
        return h_

    def show(ci):
        c = clips[ci]
        st["ups"] = [(None, [], [(thumb(ax_real, c["real"], "real view", INK, 1.0), c["real"])])]
        for k, (lab, _) in enumerate(models):
            col = tg.col_of(lab)
            a = axm[k]
            a.cla()
            Pg = c["samples"][suf][lab]
            picks = c["picks"][suf][lab]
            name = f"{short.get(lab, lab)}: " + ("one future" if len(Pg) == 1 else f"{len(Pg)} samples")
            up = tg.panel(a, c["maze"], name, col, Pg, tg.trpath(c), c["goal"], INK, plt, al_samples=0.16,
                          bold=tuple(s_ for s_, _ in picks) if len(Pg) > 1 else (), title_fs=8.5)
            views, marks = [], []
            slots = [1] if len(Pg) == 1 else list(range(len(picks)))  # LeWM's one view in the middle slot
            for r in range(3):
                if r not in slots:
                    axv[k][r].set_visible(False)
            for r, slot in enumerate(slots):
                s_, e = picks[r]
                im = c["views"][suf][lab][r]
                if len(Pg) == 1:
                    ttl = "imagined"
                else:
                    where = "no exit" if e is None else ("true exit" if e == c["exit"] else
                                                         ("trap" if e == 0 else EXIT_NAME[e].replace("exit ", "")))
                    ttl = f"{r + 1}: {where}"
                    Pb = np.concatenate([c["start"][None], Pg[s_]], 0)
                    mk = a.text(0, 0, str(r + 1), fontsize=6, color="white", ha="center", va="center", zorder=9,
                                fontweight="bold", bbox=dict(boxstyle="circle,pad=0.15", fc=col, ec="white", lw=0.5))
                    marks.append((mk, Pb))
                views.append((thumb(axv[k][slot], im, ttl, col, 1.4), im))
            st["ups"].append((up, marks, views))
        st["ci"] = ci
    show(0)
    stage = "after one round of fine-tuning" if suf else "before fine-tuning"
    txt = fig.text(0.5, 0.985, "", ha="center", va="top", fontsize=8.5, color=INK)
    seq = [(ci, min(f, len(c["truth"]))) for ci, c in enumerate(clips) for f in range(len(c["truth"]) + 1 + hold)]

    def frame(k):
        ci, t = seq[k]
        if st["ci"] != ci:
            show(ci)
        for up, marks, views in st["ups"]:
            if up is not None:
                up(t)
            for mk, Pb in marks:
                mk.set_position((Pb[t, 0], Pb[t, 1]))
            for h_, im in views:
                h_.set_data(im[t])
        c = clips[ci]
        txt.set_text(f"{c['label']}  ({ci + 1}/{n})   ·   oracle's actions, open loop, models {stage}   ·   "
                     f"decision {t} / {len(c['truth'])}")
        return []
    if os.environ.get("VIEW_PREVIEW"):  # one still of the first clip, halfway, to check the layout
        frame(next(k for k, (ci, t) in enumerate(seq) if ci == 0 and t >= len(clips[0]["truth"]) // 2))
        fig.savefig(os.environ["VIEW_PREVIEW"] + f"{suf}.png", dpi=100)
    FuncAnimation(fig, frame, frames=len(seq), blit=False).save(str(path), writer=PillowWriter(fps=10), dpi=100)
    plt.close(fig)


def check_figure(rows, path, plt):
    """held-out frames (top) and each decoder's reconstruction"""
    fig, ax = plt.subplots(len(rows), 8, figsize=(8 * 0.9, len(rows) * 0.95))
    for r, (lab, ims) in enumerate(rows):
        for j in range(8):
            ax[r, j].imshow(ims[j], interpolation="bilinear")
            ax[r, j].set_xticks([])
            ax[r, j].set_yticks([])
            ax[r, j].grid(False)
        ax[r, 0].set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gifs(clips, fig_dir):
    plt, INK, _ = td.style()
    for suf, models in tg.SETS.items():
        p = fig_dir / f"imagination_views4b{suf}.gif"
        make_gif(clips, suf, models, p, INK, plt)
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "--figs-only" in sys.argv:  # redraw the GIFs from OUT/view.pkl (no models, no GPU)
        with open(out / "view.pkl", "rb") as f:
            clips = pickle.load(f)
        maze = np.asarray(td.make_env().maze_map)
        for c in clips:
            c["maze"] = maze
            trim_still(c)
            for suf, d in c["samples"].items():
                for lab, P in d.items():
                    c["picks"][suf][lab] = pick_views(P, c["start"], c["exit"], c["truth"])
                    c["views"][suf][lab] = [c["all_views"][suf][lab][s_] for s_, _ in c["picks"][suf][lab]]
        gifs(clips, fig_dir)
        return
    reuse = os.environ.get("VIEW_REUSE_DECODERS", "0") == "1"  # load the decoders saved by an earlier run
    dec_dir = out / "decoders" if SMOKE else CKPT  # a smoke run never overwrites the full run's decoders
    dec_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    clips = tg.find_clips()
    for c in clips:
        c["label"] = f"OGBench task {c['task']}"
    clips = find_early_clips() + clips
    for i, c in enumerate(clips):
        c["real"], xy = te.render_episode(c["task"], c["seed"], c["acts"])
        assert len(c["real"]) == len(c["truth"]) + 1 and np.allclose(xy[1:], c["truth"], atol=1e-3), (c["task"], len(c["real"]))
        c["samples"], c["views"], c["picks"] = ({suf: {} for suf in tg.SETS} for _ in range(3))
        print(f"clip {i + 1}: {c['label']}, seed {c['seed']} ({c['tried']} tried), {len(c['truth'])} decisions, true exit "
              f"{c['exit']}, real frames rendered", flush=True)
    data = LeWMTeleport(H, workers=0)
    tr_px = data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as teleport_gif
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    mu, sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    a_zero = (np.zeros(10) - mu) / sd
    if reuse:
        frames = None
        px = data._h5()["pixels"]
        vrows = data.val_starts[np.linspace(0, len(data.val_starts) - 1, N_VAL).astype(int)]
        vframes = np.stack([px[int(r)] for r in vrows])
    else:
        frames, vframes = read_frames(data)
        print(f"decoder data: {len(frames)} training frames, {len(vframes)} held-out frames | {time.time() - t0:.0f}s",
              flush=True)
    meta, check = {"decoders": {}, "clips": []}, [("real", vframes[:8])]
    decs = {}
    for suf, models in tg.SETS.items():
        for lab, spec in models:
            t1 = time.time()
            wm = ac.load_wm(spec, data)
            if lab != "LeWM":
                wm.m.K_pred = tg.K
            zv = encode(wm, vframes)
            base = spec.replace("_ftdA", "")
            ck = CKPT / f"decoder_{spec.replace(':', '_')}.pt"
            if base in decs and (zv - decs[base][1]).abs().max().item() < 1e-3:
                dec = decs[base][0]  # the fine-tuned model's frozen encoder: the offline model's decoder
                meta["decoders"][spec] = {"same_encoder_as": base, "max_latent_diff": (zv - decs[base][1]).abs().max().item()}
            elif reuse and ck.exists():
                sd_ = torch.load(ck, map_location="cpu", weights_only=True)
                dec = Decoder(sd_["d"]).to(DEV)
                dec.load_state_dict(sd_["decoder"])
                dec.eval()
                meta["decoders"][spec] = {"loaded": str(ck), **sd_["metrics"]}
                decs[spec] = (dec, zv)
                print(f"[decoder {spec}] loaded {ck.name} (held-out PSNR {sd_['metrics']['val_psnr']:.1f} dB)", flush=True)
            else:
                if frames is None:
                    frames, _ = read_frames(data)
                z = encode(wm, frames)
                dec, m, rec = train_decoder(spec, z, frames, zv, vframes)
                meta["decoders"][spec] = m
                decs[spec] = (dec, zv)
                check.append((td.TITLE[lab], rec))
                torch.save({"decoder": dec.state_dict(), "d": z.shape[1], "spec": spec, "metrics": m},
                           dec_dir / f"decoder_{spec.replace(':', '_')}.pt")
                del z
            krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
            probe = ac.FastProbe(krr)
            z0 = encode(wm, np.stack([c["real"][0] for c in clips]))
            for i, c in enumerate(clips):
                A = np.concatenate([np.repeat(a_zero[None], H - 1, 0),
                                    (np.tile(np.clip(c["acts"], -1, 1), (1, te.REPEAT)) - mu) / sd], 0)[None]
                P, Z = rollout(wm, probe, z0[i:i + 1, None].repeat(1, H, 1), A, 1 if lab == "LeWM" else M_VIEW,
                               len(c["truth"]))
                picks = pick_views(P, c["start"], c["exit"], c["truth"])
                c["samples"][suf][lab], c["picks"][suf][lab] = P, picks
                allv = [decode(dec, torch.cat([z0[i:i + 1], Z[s_]], 0)) for s_ in range(len(P))]
                c.setdefault("all_views", {suf_: {} for suf_ in tg.SETS})[suf][lab] = allv
                c["views"][suf][lab] = [allv[s_] for s_, _ in picks]
                print(f"[{lab}{suf}] {c['label']} (true exit {c['exit']}): shown samples "
                      f"{[(s_, e) for s_, e in picks]}, mean distance to the true path "
                      f"{[round(float(np.linalg.norm(P[s_] - c['truth'], axis=-1).mean()), 2) for s_, _ in picks]}",
                      flush=True)
            print(f"[{lab}{suf}] {spec} | {time.time() - t1:.0f}s", flush=True)
            del wm
            torch.cuda.empty_cache()
    early = [c for c in clips if c.get("early")]
    if early:  # the early candidate whose flow models' samples land cleanly on the most exits (the first among ties)
        def score(c):
            return sum(len(c["picks"][suf][lab]) for suf in c["picks"] for lab in c["picks"][suf]
                       if len(c["samples"][suf][lab]) > 1)
        for c in early:
            print(f"early candidate {c['label']} (seed {c['seed']}): clean exits shown {score(c)} of "
                  f"{3 * sum(1 for suf in c['picks'] for lab in c['picks'][suf] if len(c['samples'][suf][lab]) > 1)}",
                  flush=True)
        best = max(early, key=score)
        clips = [best] + [c for c in clips if not c.get("early")]
        print(f"early clip: {best['label']} (seed {best['seed']})", flush=True)
    for c in clips:  # end each clip where the true path stops making progress, then re-pick on what is shown
        trim_still(c)
        for suf, d in c["samples"].items():
            for lab, P in d.items():
                c["picks"][suf][lab] = pick_views(P, c["start"], c["exit"], c["truth"])
                c["views"][suf][lab] = [c["all_views"][suf][lab][s_] for s_, _ in c["picks"][suf][lab]]
    plt, INK, _ = td.style()
    if len(check) > 1:
        check_figure(check, fig_dir / "decoder_check.png", plt)
    keep = ("task", "label", "seed", "exit", "start", "goal", "truth", "real", "samples", "picks", "views", "all_views")
    with open(out / "view.pkl", "wb") as f:
        pickle.dump([{k: c[k] for k in keep} for c in clips], f)
    gifs(clips, fig_dir)
    meta["clips"] = [{"task": c["task"], "label": c["label"], "seed": c["seed"], "true_exit": c["exit"],
                      "shown": {suf: {lab: [[int(s_), e] for s_, e in v] for lab, v in d.items()}
                                for suf, d in c["picks"].items()}} for c in clips]
    (out / "view.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
