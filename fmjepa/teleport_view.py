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
         its one future. Flow models: three samples, one per teleporter exit (a sample's exit: the exit it is at within
         WIN decisions after the true teleport), the true exit on top (its sample closest to the true path),
         numbered as in the maze (pick_views).
outputs  paper/figs/v2/teleport/imagination_views4{,_ft}.gif (an early-teleport clip, then OGBench's clips; offline / fine-tuned,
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
WIN = 3  # decisions after the true teleport in which a sample's position decides its exit
M_VIEW = int(os.environ.get("VIEW_M", 2 if SMOKE else 16))  # flow samples per clip: enough to land on every exit
EARLY_TELE, EARLY_AFTER, EARLY_SEED = 5, 25, 7  # the early-teleport clip: teleport within 5 decisions, >= 25 after it


def find_early_clip():
    """the first GIF clip (the user, 2026-12-09: "add a sample where the teleport happens early on so that the distinct
    possibilities are more pronounced"): (start, goal) cell pairs drawn in a fixed order (seed EARLY_SEED), the start
    one or two cells from a teleporter, any open goal; the first episode of OGBench's teleport-taking oracle (as
    teleport_gif.find_clips: unit vector to the BFS subgoal, each action held 5 env steps, OGBench's start noise and exit
    from the episode seed) with exactly one teleport, within its first EARLY_TELE decisions, landing on an open exit,
    that reaches the goal within T_MAX decisions with at least EARLY_AFTER decisions after the teleport"""
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    env = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=te.MAX_STEPS)
    u = env.unwrapped
    maze = u.maze_map.copy()
    cells = [(i, j) for i in range(maze.shape[0]) for j in range(maze.shape[1])
             if maze[i, j] == 0 and (i, j) != tuple(te.SEALED_IJ) and (i, j) not in te.TELE_IN_IJ]
    near = [c for c in cells if any(1 <= abs(c[0] - t[0]) + abs(c[1] - t[1]) <= 2 for t in te.TELE_IN_IJ)]
    rng = np.random.default_rng(EARLY_SEED)
    for attempt in range(5000):
        s_ij, g_ij = near[rng.integers(len(near))], cells[rng.integers(len(cells))]
        seed = 400000 + attempt
        np.random.seed(seed)
        env.reset(seed=seed, options=dict(task_info=dict(init_ij=s_ij, goal_ij=g_ij)))
        start, goal = u.get_xy().copy(), np.asarray(u.cur_goal_xy, np.float64).copy()
        acts, P, exits, first, ok = [], [], [], None, False
        for k in range(tg.T_MAX):
            a = te.oracle_action(maze, u.get_xy(), goal)
            done = False
            for _ in range(te.REPEAT):
                x0 = u.get_xy().copy()
                _, _, term, trunc, info = env.step(a)
                if np.linalg.norm(u.get_xy() - x0) > 2.0:
                    exits.append(int(np.linalg.norm(te.EXIT_XY - u.get_xy()[None], axis=1).argmin()))
                    first = k if first is None else first
                if info.get("success", 0.0) > 0:
                    ok = True
                if term or trunc:
                    done = True
                    break
            acts.append(np.asarray(a, np.float64))
            P.append(u.get_xy().copy())
            if done:
                break
        if (ok and len(exits) == 1 and exits[0] != 0 and first is not None and first < EARLY_TELE
                and len(P) - first - 1 >= EARLY_AFTER):
            return {"task": (tuple(int(x) for x in s_ij), tuple(int(x) for x in g_ij)), "seed": int(seed), "start": start,
                    "goal": goal, "acts": np.array(acts), "truth": np.array(P), "exit": exits[0], "maze": np.asarray(maze),
                    "tried": attempt + 1,
                    "label": f"start {tuple(s_ij)}, goal {tuple(g_ij)}: teleport at decision {first + 1}"}
    raise SystemExit("no episode passes the early-teleport rule")


def landing(P, start, truth):
    """each sample's exit at the true teleport: the first of the WIN decisions after the true jump at which the sample
    is within 2.5 units of an exit centre (by position, not step length: an exit next to the teleporter is a short
    step away), else None"""
    tr = np.concatenate([start[None], truth], 0)
    kt = int(np.flatnonzero(np.linalg.norm(np.diff(tr, axis=0), axis=1) > tg.JUMP)[0])
    Pf = np.concatenate([np.repeat(start[None, None], len(P), 0), P], 1)
    out = []
    for s in range(len(P)):
        lab = None
        for k in range(kt + 1, min(kt + 1 + WIN, Pf.shape[1])):
            dist = np.linalg.norm(te.EXIT_XY - Pf[s, k][None], axis=1)
            if dist.min() <= 2.5:
                lab = int(dist.argmin())
                break
        out.append(lab)
    return out


def pick_views(P, start, true_exit, truth):
    """samples to show: [(sample, exit)]. LeWM (one sample): itself. Flow models: three, one per teleporter exit where a
    sample lands there: on top the sample closest to the true path among those landing on the true exit (if none does,
    the closest sample overall), then the closest sample on each other exit; filled up to three with the next closest
    samples"""
    land = landing(P, start, truth)
    if len(P) == 1:
        return [(0, land[0])]
    md = np.linalg.norm(P - truth[None], axis=-1).mean(1)
    order = list(np.argsort(md))
    on_true = [s for s in order if land[s] == true_exit]
    top = on_true[0] if on_true else order[0]
    out, used = [(int(top), land[top])], {land[top]}
    for e in [true_exit] + [x for x in range(3) if x != true_exit]:
        if e in used:
            continue
        cand = [s for s in order if land[s] == e]
        if cand:
            out.append((int(cand[0]), e))
            used.add(e)
    for s in order:
        if len(out) >= 3:
            break
        if int(s) not in [x for x, _ in out]:
            out.append((int(s), land[s]))
    return out[:3]


def make_gif(clips, suf, models, path, INK, plt):
    """one real view, then each model's maze with its imagined views beside it (LeWM: its one future; flow models: one
    sample per teleporter exit, the true exit on top, numbered as in the maze); one legend; the clips one after another,
    then the GIF loops (as teleport_gif.make_gif)"""
    from matplotlib.animation import FuncAnimation, PillowWriter
    hold, n = 15, len(clips)
    fig = plt.figure(figsize=(13.6, 4.15))
    ratios = [1.0] + [3.0, 1.0] * len(models)
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios, left=0.008, right=0.995, top=0.88, bottom=0.17,
                          wspace=0.06)
    ax_real = fig.add_subplot(gs[0].subgridspec(3, 1, hspace=0.32)[0])
    axm, axv = [], []
    for k in range(len(models)):
        axm.append(fig.add_subplot(gs[1 + 2 * k]))
        sub = gs[2 + 2 * k].subgridspec(3, 1, hspace=0.32)
        axv.append([fig.add_subplot(sub[r]) for r in range(3)])
    st = {"ci": None, "ups": None}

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
        ax_.set_title(ttl, fontsize=7, color=col, pad=2)
        return h_

    def show(ci):
        c = clips[ci]
        st["ups"] = [(None, [], [(thumb(ax_real, c["real"], "real view", INK, 0.8), c["real"])])]
        for k, (lab, _) in enumerate(models):
            col = tg.col_of(lab)
            a = axm[k]
            a.cla()
            Pg = c["samples"][suf][lab]
            up = tg.panel(a, c["maze"], tg.title(lab, suf, len(Pg)), col, Pg, tg.trpath(c), c["goal"], INK, plt)
            picks, views, marks = c["picks"][suf][lab], [], []
            for r in range(3):
                if r >= len(picks):
                    axv[k][r].set_visible(False)
                    continue
                s_, e = picks[r]
                im = c["views"][suf][lab][r]
                if len(Pg) == 1:
                    ttl = "imagined view"
                else:
                    ttl = f"{r + 1}: " + ("no exit" if e is None else EXIT_NAME[e]) + (" (true)" if e == c["exit"] else "")
                    Pb = np.concatenate([c["start"][None], Pg[s_]], 0)
                    mk = a.text(0, 0, str(r + 1), fontsize=6.5, color="white", ha="center", va="center", zorder=9,
                                fontweight="bold", bbox=dict(boxstyle="circle,pad=0.18", fc=col, ec="white", lw=0.6))
                    marks.append((mk, Pb))
                views.append((thumb(axv[k][r], im, ttl, col, 1.5), im))
            st["ups"].append((up, marks, views))
        st["ci"] = ci
    show(0)
    tg.legend(fig, INK, 7, fs=6.3, open_exit=True)
    fig.text(0.5, 0.075, "numbers: the samples whose decoded views are shown, one per teleporter exit (the true exit "
             "first); every view is decoded from the model's own latent", ha="center", fontsize=6.3, color=INK)
    txt = fig.text(0.5, 0.985, "", ha="center", va="top", fontsize=8, color=INK)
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
        txt.set_text(f"{c['label']} ({ci + 1}/{n}): OGBench oracle's actions, open loop, the same start frame for every "
                     f"model: decision {t} / {len(c['truth'])}")
        return []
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
        p = fig_dir / f"imagination_views4{suf}.gif"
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
    clips = [find_early_clip()] + clips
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
