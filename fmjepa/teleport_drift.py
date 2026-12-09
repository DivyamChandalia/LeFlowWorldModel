"""Open-loop drift and artifacts of the teleport world models, and a comparison GIF of their imagination (the user,
2026-12-07: "I think diffusion forcing is helping with open loop drifts and reduced artifacting due to training with
noisy context we should generate some plots for this"; analyses chosen: long open-loop drift, artifacts along rollouts,
off-data actions; "Can you also create some gifs of the models in imagination you can use probes to get the position",
"Just a comparison gif of all the imagination differences use k4 for this", "This can be the top element in the GitHub
readme").

Models (decision-rate data, epoch 10, as the actor-critics): LeWM TA5_lewm_lam0.13; seq-flow TA5_seqflow_lam0.16 and DF
seq-flow TA5_dfseqflow_lam0.16, each at K = 2 and K = 4 Euler steps per prediction. Positions are decoded from latents by
each model's RBF probe (KRR on the same 8000 TRAIN frames as the K selection, fmjepa/teleport_ac.py ksel).

1. true actions (VAL): N_WIN windows of 3 real history frames (no jump inside the history), T_TRUE decisions open loop
   with the recorded actions, M samples per window for the flows (LeWM is deterministic). Per step: energy score of the
   decoded position against the true one (maze units; for LeWM the plain error), windows without / with a teleport in
   the horizon separately, and the copy baseline (the last history position).
2. artifacts on the same rollouts, per step: decoded position inside a wall cell (or off the map); spurious leap (moves
   > 2 units in one decision while the true trajectory does not teleport at that step; a real decision moves <= 1.41
   units), cumulative over the horizon; distance of the predicted latent to the nearest of N_BANK real TRAIN latents
   (same encoder), as a ratio to the median distance of real VAL latents (1 = as close to the data as real frames).
3. off-data actions, true positions from OGBench's simulator (pointmaze-teleport-v0, held for 5 env steps as in the
   data, no rendering), from VAL history windows: (a) random: i.i.d. uniform actions in [-1, 1]^2, (b) persistent: a
   random unit direction held for HOLD decisions (walks into walls and keeps pushing), T_OFF decisions; (c) wall push:
   a unit action into an adjacent wall for T_WALL decisions (the true agent stops at the wall). Windows whose simulated
   path enters a teleporter are dropped (the outcome is random). Same metrics; for (c) also the displacement along the
   push, predicted vs true. Check: the simulator replays the recorded actions of the true-action windows (no teleport)
   and must reproduce the recorded positions ("sim_check", maze units).
4. GIF (K = 4, as the user asked): LeWM | seq-flow K=4 | DF K=4 imagining the same VAL window, which passes through a
   teleporter: the true path and each model's M samples (one for LeWM), decoded by the probes. Window rule, fixed
   before any model runs: exactly one teleport, between decisions 5 and 15, landing at an exit other than the sealed
   (1,7); of those, the most true movement after the jump.
Outputs: OUT/drift.json (all curves), v2/paper_data/teleport/drift_summary.{csv,md},
paper/figs/v2/teleport/drift_{true,artifacts,offdata,wallpush}.{pdf,png},
paper/figs/v2/teleport/imagination_k4_{lewm,seqflow_k4,dfseqflow_k4}.{gif,png} (one per model, same window and frames,
for the README; the user: "three different gifs for each model and then put them next to each other at the top readme")
and imagination_k4.{pdf,png} (the three last frames side by side). SMOKE=1: tiny sizes, figures / tables under OUT.
usage: teleport_drift.py OUT [--figs-only]"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("AC_COMPILE", "0")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import probe_eval_teleport as pe  # noqa: E402
import teleport_ac as ac  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from teleport_env import EXIT_XY, REPEAT, TELE_IN_IJ, ij_to_xy  # noqa: E402

REPO = ROOT.parent
DEV, AMP, H, SMOKE = ac.DEV, ac.AMP, ac.H, ac.SMOKE
N_WIN = 32 if SMOKE else 512
M = 2 if SMOKE else 8
T_TRUE, T_OFF, T_WALL = (12, 8, 6) if SMOKE else (100, 50, 20)
HOLD = 10
N_BANK, N_REF = (5000, 2000) if SMOKE else (100000, 20000)
JUMP_RANGE = (2, 8) if SMOKE else (5, 15)
MODELS = [("LeWM", "lewm:TA5_lewm_lam0.13", [None]), ("seq-flow", "TA5_seqflow_lam0.16", [2, 4]),
          ("DF seq-flow", "TA5_dfseqflow_lam0.16", [2, 4])]
# DRIFT_MODELS=corrected: the same analysis and GIFs for round 1's corrected models (fmjepa/teleport_ft.py, variant A;
# the user, 2026-12-08: "can we get new gifs with the finetuned models casue in the current gifs its going through the
# walls"): same windows, seeds and GIF window; every output name gets the suffix _ft
CORRECTED = os.environ.get("DRIFT_MODELS", "offline") == "corrected"
SUFFIX = os.environ.get("DRIFT_SUFFIX", "_ft" if CORRECTED else "")  # DRIFT_SUFFIX: another output suffix
if CORRECTED:
    MODELS = [(a, s + "_ftdA", k) for a, s, k in MODELS]
GIF = ("LeWM", "seq-flow K=4", "DF seq-flow K=4")
COL = {"LeWM": "#2A78D6", "seq-flow": "#EB6834", "DF seq-flow": "#1BAF7A"}
SEED = {"true": 21, "random": 22, "persistent": 23, "wall": 24}
STEPS_REPORT = (1, 10, 25, 50, 100)


def label(arm, K):
    return arm if K is None else f"{arm} K={K}"


# ----------------------------------------------------------------------------- data, windows, simulator
def in_wall(P, maze):
    i = np.floor((P[..., 1] + 6) / 4).astype(int)
    j = np.floor((P[..., 0] + 6) / 4).astype(int)
    ok = (i >= 0) & (i < maze.shape[0]) & (j >= 0) & (j < maze.shape[1])
    w = np.ones(P.shape[:-1], bool)
    w[ok] = maze[i[ok], j[ok]] == 1
    return w


def make_env():
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    env = gymnasium.make("pointmaze-teleport-v0")
    env.reset(seed=0, options=dict(task_id=1))
    return env.unwrapped


def simulate(u, start, acts2, seed0):
    """start (W, 2) positions, acts2 (W, T, 2) actions held REPEAT env steps each -> positions after every decision
    (W, T, 2) and whether the path teleported (W,)"""
    W, T = acts2.shape[:2]
    P, tele = np.zeros((W, T, 2)), np.zeros(W, bool)
    for w in range(W):
        np.random.seed(seed0 + w)  # OGBench draws the teleport exit from the global RNG
        q = u.data.qpos.copy()
        q[:2] = start[w]
        u.set_state(q, np.zeros_like(u.data.qvel))
        for t in range(T):
            a = np.clip(np.asarray(acts2[w, t], np.float64), -1, 1)
            for _ in range(REPEAT):
                x0 = u.get_xy().copy()
                u.step(a)
                if np.linalg.norm(u.get_xy() - x0) > 2.0:
                    tele[w] = True
            P[w, t] = u.get_xy()
    return P, tele


def nn_dist(Q, B, bs=2048):
    return torch.cat([torch.cdist(Q[i:i + bs], B).min(1).values for i in range(0, len(Q), bs)])


@torch.no_grad()
def rollout(wm, probe, z0, A, n_s, T, seed, bank):
    """z0 (W, H, D) history latents, A (W, T+H-1, 10) normalised actions -> decoded positions (W, n_s, T, 2), per-step
    median distance of the predicted latents to the nearest bank latent (T,)"""
    W = len(z0)
    zh = z0.repeat_interleave(n_s, 0)
    At = torch.from_numpy(A.astype(np.float32)).to(DEV).repeat_interleave(n_s, 0)
    g = torch.Generator(device=DEV).manual_seed(seed)
    P, nn = [], []
    for h in range(T):
        noise = torch.randn(len(zh), H, zh.shape[-1], device=DEV, generator=g)
        with torch.autocast(**AMP):
            zn = wm.step(zh, At[:, h:h + H], noise).float()
        P.append(probe(zn).cpu().numpy())
        nn.append(nn_dist(zn, bank).median().item())
        zh = torch.cat([zh[:, 1:], zn[:, None]], 1)
    return np.stack(P, 1).reshape(W, n_s, T, 2).astype(np.float64), np.array(nn)


def metrics(P, truth, last, p_last, maze, nn, ref):
    """P (W, S, T, 2) decoded positions, truth (W, T, 2), last (W, 2) true and p_last (W, 2) decoded last history
    positions -> per-step curves"""
    W, S, T, _ = P.shape
    t1 = np.linalg.norm(P - truth[:, None], axis=-1).mean(1)  # (W, T)
    t2 = (np.linalg.norm(P[:, :, None] - P[:, None], axis=-1).sum((1, 2)) / (S * (S - 1))) if S > 1 else 0.0
    es = t1 - 0.5 * t2
    prev = np.concatenate([np.repeat(p_last[:, None, None], S, 1), P[:, :, :-1]], 2)
    leap = np.linalg.norm(P - prev, axis=-1) > 2.0  # (W, S, T)
    tprev = np.concatenate([last[:, None], truth[:, :-1]], 1)
    tjump = np.linalg.norm(truth - tprev, axis=-1) > 2.0  # (W, T)
    spur = leap & ~tjump[:, None]
    cum = np.cumsum(spur, 2) > 0

    def ms(x):  # mean and 95% half-width over windows
        return x.mean(0).tolist(), (1.96 * x.std(0) / np.sqrt(max(1, len(x) - 1))).tolist()
    out = {"windows": int(W), "samples": int(S)}
    out["es"], out["es_ci"] = ms(es)
    out["copy"] = np.linalg.norm(truth - last[:, None], axis=-1).mean(0).tolist()
    out["in_wall"] = in_wall(P, maze).mean((0, 1)).tolist()
    out["leap"] = spur.mean((0, 1)).tolist()
    out["leap_cum"] = cum.mean((0, 1)).tolist()
    out["offman"] = (nn / ref).tolist()
    return out, es, tjump


# ----------------------------------------------------------------------------- figures
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})
    return plt, INK, MUTED


def line_style(lab):
    arm = lab.split(" K=")[0]
    return COL[arm], ("--" if lab.endswith("K=4") else "-")


def curves_fig(plt, res, sets, keys, titles, fig_dir, name, MUTED, copy_key=None):
    fig, ax = plt.subplots(len(sets), len(keys), figsize=(2.6 * len(keys), 2.2 * len(sets)), squeeze=False)
    for r, (sname, stitle) in enumerate(sets):
        for c, (key, ktitle) in enumerate(zip(keys, titles)):
            a = ax[r, c]
            for lab, d in res.items():
                if sname not in d:
                    continue
                y = np.array(d[sname][key])
                x = np.arange(1, len(y) + 1)
                col, ls = line_style(lab)
                a.plot(x, y, color=col, ls=ls, label=lab)
                if key == "es":
                    ci = np.array(d[sname]["es_ci"])
                    a.fill_between(x, y - ci, y + ci, color=col, alpha=0.12, lw=0)
            if key == "es" and copy_key:
                y = np.array(next(iter(res.values()))[sname]["copy"])
                a.plot(np.arange(1, len(y) + 1), y, color=MUTED, ls=":", label="copy last position")
            if key == "offman":
                a.axhline(1.0, color=MUTED, lw=0.8, ls=":")
            a.set_title(f"{stitle}: {ktitle}" if len(sets) > 1 else ktitle)
            a.set_xlabel("decisions ahead (open loop)")
    h, lab_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab_, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"{name}{SUFFIX}.{ext}")
    plt.close(fig)


def draw_maze(a, maze, plt):
    from matplotlib.patches import Circle, Rectangle
    for i in range(maze.shape[0]):
        for j in range(maze.shape[1]):
            if maze[i, j] == 1:
                a.add_patch(Rectangle((4 * j - 6, 4 * i - 6), 4, 4, color="#D9D6CF", lw=0))
    for ij in TELE_IN_IJ:
        x, y = ij_to_xy(ij)
        a.add_patch(Circle((x, y), 1.5, fill=False, ec="#8A5CC7", ls="--", lw=1.0))
    for k, (x, y) in enumerate(EXIT_XY):
        a.add_patch(Circle((x, y), 1.0, color="#C0392B" if k == 0 else "#8A5CC7", alpha=0.25, lw=0))
    a.set_xlim(-6.2, 42.2)
    a.set_ylim(-6.2, 30.2)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.grid(False)


SLUG = {"LeWM": "lewm", "seq-flow K=4": "seqflow_k4", "DF seq-flow K=4": "dfseqflow_k4"}
TITLE = {"LeWM": "LeWM", "seq-flow K=4": "seq-flow (K=4)", "DF seq-flow K=4": "DF seq-flow (K=4)"}


def panel(a, maze, lab, Pg, tr, INK, plt):
    """one model's imagination on the maze; returns update(t) drawing decisions 0..t"""
    draw_maze(a, maze, plt)
    col = COL[lab.split(" K=")[0]]
    S = Pg.shape[0]
    a.set_title(f"{TITLE[lab]}{', corrected' if CORRECTED else ''}: {'deterministic' if S == 1 else f'{S} imagined samples'}", fontsize=9)
    lt, = a.plot([], [], color=INK, lw=1.6, zorder=3)
    pt, = a.plot([], [], "o", color=INK, ms=6, zorder=4)
    trails = [a.plot([], [], color=col, lw=0.9, alpha=0.35, zorder=2)[0] for _ in range(S)]
    dots, = a.plot([], [], "o", color=col, ms=5.5, mec="white", mew=0.6, zorder=5)
    Pf = np.concatenate([np.repeat(tr[None, :1], S, 0), Pg], 1)  # start every sample at the last history position

    def update(t):
        lt.set_data(tr[:t + 1, 0], tr[:t + 1, 1])
        pt.set_data([tr[t, 0]], [tr[t, 1]])
        for s_, tl in enumerate(trails):
            tl.set_data(Pf[s_, :t + 1, 0], Pf[s_, :t + 1, 1])
        dots.set_data(Pf[:, t, 0], Pf[:, t, 1])
    return update


def legend(fig, INK, ncol):
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=INK, marker="o", ms=4), Line2D([], [], color="#888", marker="o", ls="", ms=4),
                Line2D([], [], color="#8A5CC7", ls="--"), Line2D([], [], color="#C0392B", marker="o", ls="", alpha=0.4)],
               ["true path", "imagined (probe-decoded)", "teleporter", "sealed trap exit"], loc="lower center",
               ncol=ncol, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=0.8)


def make_gifs(plt, maze, truth, last, gif, fig_dir, INK):
    """one GIF per model (same window, frames and speed, so they play in step side by side: README), its last frame
    as a still, and a combined still of the three"""
    from matplotlib.animation import FuncAnimation, PillowWriter
    labs = [lab for lab in GIF if lab in gif]
    T = len(truth)
    tr = np.concatenate([last[None], truth], 0)
    hold = 15
    for lab in labs:
        fig, a = plt.subplots(figsize=(3.9, 3.7))
        update = panel(a, maze, lab, gif[lab], tr, INK, plt)
        txt = a.text(0.5, -0.04, "", transform=a.transAxes, ha="center", va="top", fontsize=8, color=INK)
        legend(fig, INK, 2)
        fig.tight_layout(rect=(0, 0.1, 1, 1))

        def frame(f, update=update, txt=txt):
            t = min(f, T)
            update(t)
            txt.set_text(f"open loop, recorded actions: decision {t} / {T}")
            return []
        anim = FuncAnimation(fig, frame, frames=T + 1 + hold, blit=False)
        anim.save(str(fig_dir / f"imagination_k4_{SLUG[lab]}{SUFFIX}.gif"), writer=PillowWriter(fps=10), dpi=100)
        frame(T)
        fig.savefig(fig_dir / f"imagination_k4_{SLUG[lab]}{SUFFIX}.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(1, len(labs), figsize=(3.7 * len(labs), 3.5))
    for a, lab in zip(np.atleast_1d(ax), labs):
        panel(a, maze, lab, gif[lab], tr, INK, plt)(T)
    legend(fig, INK, 4)
    fig.suptitle(f"same 3 history frames and the same {T} recorded actions: open-loop imagination, positions decoded "
                 "by each model's probe", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"imagination_k4{SUFFIX}.{ext}")
    plt.close(fig)


def figures(res, fig_dir):
    """the drift_* figures from the curves (also from a saved drift.json: teleport_drift.py OUT --figs-only)"""
    plt, INK, MUTED = style()
    # recorded actions: windows without a teleport (log scale: the copy baseline is ~30x the models) / with one
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for a, (sname, t, logy) in zip(ax, (("true_noteleport", "no teleport in the horizon", True),
                                         ("true_teleport", "a teleport in the horizon", False))):
        for lab, d in res.items():
            y, ci = np.array(d[sname]["es"]), np.array(d[sname]["es_ci"])
            x = np.arange(1, len(y) + 1)
            col, ls = line_style(lab)
            a.plot(x, y, color=col, ls=ls, label=lab)
            a.fill_between(x, np.maximum(y - ci, 1e-3), y + ci, color=col, alpha=0.12, lw=0)
        y = np.array(next(iter(res.values()))[sname]["copy"])
        a.plot(np.arange(1, len(y) + 1), y, color=MUTED, ls=":", label="copy last position")
        if logy:
            a.set_yscale("log")
        a.set_title(f"recorded actions, {t}")
        a.set_xlabel("decisions ahead (open loop)")
        a.set_ylabel("energy score of position (maze units)")
    h, lab_ = ax[0].get_legend_handles_labels()
    fig.legend(h, lab_, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"drift_true{SUFFIX}.{ext}")
    plt.close(fig)
    curves_fig(plt, res, [("true", "recorded actions")], ["in_wall", "leap_cum", "offman"],
               ["decoded position inside a wall", "rollouts with a spurious leap", "latent distance to data (x real)"],
               fig_dir, "drift_artifacts", MUTED)
    curves_fig(plt, res, [("random", "random actions"), ("persistent", "persistent random"), ("wall", "wall push")],
               ["es", "in_wall", "leap_cum", "offman"],
               ["position ES", "inside a wall", "spurious leap", "latent distance (x real)"], fig_dir, "drift_offdata",
               MUTED, copy_key=True)
    fig, a = plt.subplots(figsize=(3.6, 2.6))
    T = len(next(iter(res.values()))["wall"]["push_true"])
    a.plot(np.arange(1, T + 1), next(iter(res.values()))["wall"]["push_true"], color=INK, lw=2.0, label="true (simulator)")
    for lab, d in res.items():
        col, ls = line_style(lab)
        a.plot(np.arange(1, T + 1), d["wall"]["push_pred"], color=col, ls=ls, label=lab)
    a.set_xlabel("decisions pushing into the wall")
    a.set_ylabel("displacement along the push\n(maze units)")
    a.legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"drift_wallpush{SUFFIX}.{ext}")
    plt.close(fig)
    return plt, INK, MUTED


# ----------------------------------------------------------------------------- main
def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    tab_dir = out / "tables" if SMOKE else REPO / "v2/paper_data/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    if "--figs-only" in sys.argv:  # re-draw the drift_* figures from OUT/drift.json (no models, no GIFs)
        figures(json.loads((out / "drift.json").read_text())["curves"], fig_dir)
        print(f"figures re-drawn from {out / 'drift.json'} -> {fig_dir}", flush=True)
        return
    t0 = time.time()
    torch.manual_seed(0)
    data = LeWMTeleport(H, workers=0)
    vf = h5py.File(ac.val_file(data), "r")
    val = {k: vf[k][:] for k in ("state", "action", "episode_idx")}
    v_px, tr_px = vf["pixels"], data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as ksel
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    act_mu, act_sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    xy, ep = val["state"][:, :2].astype(np.float64), val["episode_idx"]
    u = make_env()
    maze = np.asarray(u.maze_map)

    # windows: 3 history rows in one episode without a jump
    hist_ok = np.flatnonzero((ep[:-2] == ep[2:]) & (np.linalg.norm(xy[1:-1] - xy[:-2], axis=1) <= 2.0)
                             & (np.linalg.norm(xy[2:] - xy[1:-1], axis=1) <= 2.0))
    L = T_TRUE + H - 1
    full = hist_ok[hist_ok < len(ep) - L]
    full = full[ep[full] == ep[full + L]]
    rows = np.sort(np.random.default_rng(5).choice(full, N_WIN, replace=False))
    sets = {}

    def hist_act(r):  # the 2 history actions (rows r, r+1), normalised
        return (val["action"][r[:, None] + np.arange(H - 1)] - act_mu) / act_sd

    def tile(a2):  # (W, T, 2) executed actions -> the model's normalised 10-d action (held for 5 steps)
        return (np.tile(np.clip(a2, -1, 1), (1, 1, 5)) - act_mu) / act_sd

    truth = xy[rows[:, None] + H + np.arange(T_TRUE)]
    last = xy[rows + H - 1]
    sets["true"] = {"rows": rows, "A": (val["action"][rows[:, None] + np.arange(T_TRUE + H - 1)] - act_mu) / act_sd,
                    "truth": truth, "last": last, "T": T_TRUE}
    # simulator check: replay the recorded actions of windows without a teleport
    tj = np.linalg.norm(truth - np.concatenate([last[:, None], truth[:, :-1]], 1), axis=-1) > 2.0
    chk = np.flatnonzero(~tj.any(1))[:64]
    a2 = val["action"][rows[chk][:, None] + H - 1 + np.arange(10)][..., :2]
    Ps, _ = simulate(u, last[chk], a2, 9000)
    sim_check = float(np.abs(Ps - truth[chk, :10]).max())
    print(f"simulator check (recorded actions, {len(chk)} windows x 10 decisions): max |error| {sim_check:.4f}",
          flush=True)
    rng = np.random.default_rng(6)
    for name, T, acts2 in (("random", T_OFF, rng.uniform(-1, 1, (N_WIN, T_OFF, 2))),
                           ("persistent", T_OFF, None)):
        if acts2 is None:
            th = rng.uniform(0, 2 * np.pi, (N_WIN, -(-T // HOLD)))
            acts2 = np.repeat(np.stack([np.cos(th), np.sin(th)], -1), HOLD, 1)[:, :T]
        P_true, tele = simulate(u, last, acts2, 10000 * SEED[name])
        keep = ~tele
        sets[name] = {"rows": rows[keep], "A": np.concatenate([hist_act(rows[keep]), tile(acts2[keep])], 1),
                      "truth": P_true[keep], "last": last[keep], "T": T, "dropped_teleport": int(tele.sum())}
    # wall push: windows whose last history cell has a wall neighbour
    lx = xy[hist_ok + H - 1]
    ci, cj = np.floor((lx[:, 1] + 6) / 4).astype(int), np.floor((lx[:, 0] + 6) / 4).astype(int)
    DIRS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])  # +x (j+1), -x, +y (i+1), -y
    nb = np.stack([maze[ci, cj + 1], maze[ci, cj - 1], maze[ci + 1, cj], maze[ci - 1, cj]], 1) == 1
    tele_cell = np.zeros(len(ci), bool)
    for (ti, tj_) in TELE_IN_IJ:
        tele_cell |= (ci == ti) & (cj == tj_)
    cand = np.flatnonzero(nb.any(1) & ~tele_cell)
    pick = np.sort(np.random.default_rng(7).choice(cand, N_WIN, replace=False))
    rows_w = hist_ok[pick]
    d = np.array([DIRS[np.random.default_rng(int(r)).choice(np.flatnonzero(nb[p]))] for p, r in zip(pick, rows_w)])
    acts2 = np.repeat(d[:, None], T_WALL, 1)
    last_w = xy[rows_w + H - 1]
    P_true, tele = simulate(u, last_w, acts2, 10000 * SEED["wall"])
    keep = ~tele
    sets["wall"] = {"rows": rows_w[keep], "A": np.concatenate([hist_act(rows_w[keep]), tile(acts2[keep])], 1),
                    "truth": P_true[keep], "last": last_w[keep], "T": T_WALL, "dir": d[keep],
                    "dropped_teleport": int(tele.sum())}
    # GIF window (rule fixed before any model runs)
    exit_of = lambda p: int(np.linalg.norm(EXIT_XY - p, axis=1).argmin())  # noqa: E731
    gif_w, best = None, -1.0
    for w in range(len(rows)):
        js = np.flatnonzero(tj[w])
        if len(js) == 1 and JUMP_RANGE[0] <= js[0] <= JUMP_RANGE[1] and exit_of(truth[w, js[0]]) != 0:
            mv = np.linalg.norm(np.diff(truth[w, js[0]:], axis=0), axis=1).sum()
            if mv > best:
                gif_w, best = w, mv
    if gif_w is None:  # no window passes the rule (the smoke check's 32 windows): the one with the most true movement
        gif_w = int(np.argmax(np.linalg.norm(np.diff(truth, axis=1), axis=-1).sum(1)))
    print(f"sets: " + ", ".join(f"{k} {len(v['rows'])} windows x {v['T']}" + (f" ({v['dropped_teleport']} dropped: "
                                                                              "teleport)" if "dropped_teleport" in v else "")
                                for k, v in sets.items()) + f" | GIF window {gif_w} | {time.time() - t0:.0f}s", flush=True)

    res, gif = {}, {}
    for arm, spec, Ks in MODELS:
        t1 = time.time()
        wm = ac.load_wm(spec, data)
        krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
        probe = ac.FastProbe(krr)
        bank = ac.encode_all(wm, tr_px, N_BANK)
        ref = nn_dist(ac.encode_all(wm, v_px, N_REF), bank).median().item()
        zcache = {}
        for name, s in sets.items():
            zcache[name] = pe.encode_rows(wm, v_px, (s["rows"][:, None] + np.arange(H)).reshape(-1)).float().view(
                len(s["rows"]), H, -1)
        print(f"[{arm}] probe c {krr.c} alpha {krr.a} | bank {N_BANK} | real-latent NN median {ref:.4f} | "
              f"{time.time() - t1:.0f}s", flush=True)
        for K in Ks:
            if K is not None:
                wm.m.K_pred = K
            lab = label(arm, K)
            n_s = 1 if K is None else M
            res[lab] = {}
            for name, s in sets.items():
                t2 = time.time()
                P, nn = rollout(wm, probe, zcache[name], s["A"], n_s, s["T"], SEED[name], bank)
                p_last = probe(zcache[name][:, -1]).cpu().numpy().astype(np.float64)
                r, _, _ = metrics(P, s["truth"], s["last"], p_last, maze, nn, ref)
                if name == "true":
                    tw = (np.linalg.norm(s["truth"] - np.concatenate([s["last"][:, None], s["truth"][:, :-1]], 1),
                                         axis=-1) > 2.0).any(1)
                    for sub, msk in (("true_noteleport", ~tw), ("true_teleport", tw)):
                        rs, _, _ = metrics(P[msk], s["truth"][msk], s["last"][msk], p_last[msk], maze, nn, ref)
                        res[lab][sub] = rs
                    if lab in GIF and gif_w is not None:
                        gif[lab] = P[gif_w]
                if name == "wall":
                    r["push_pred"] = ((P - s["last"][:, None, None]) * s["dir"][:, None, None]).sum(-1).mean((0, 1)).tolist()
                    r["push_true"] = ((s["truth"] - s["last"][:, None]) * s["dir"][:, None]).sum(-1).mean(0).tolist()
                res[lab][name] = r
                print(f"[{lab}] {name}: ES h1 {r['es'][0]:.2f} h{s['T']} {r['es'][-1]:.2f} (copy {r['copy'][-1]:.2f}) | "
                      f"in wall {r['in_wall'][-1]:.3f} | spurious leaps by h{s['T']} {r['leap_cum'][-1]:.3f} | "
                      f"off-manifold x{r['offman'][-1]:.2f} | {time.time() - t2:.0f}s", flush=True)
        del wm, bank
        torch.cuda.empty_cache()

    meta = {"models": {a: s for a, s, _ in MODELS}, "N_WIN": N_WIN, "M": M, "T": [T_TRUE, T_OFF, T_WALL], "HOLD": HOLD,
            "N_BANK": N_BANK, "N_REF": N_REF, "sim_check_max_abs_err": sim_check,
            "windows": {k: len(v["rows"]) for k, v in sets.items()},
            "dropped_teleport": {k: v.get("dropped_teleport", 0) for k, v in sets.items()},
            "gif_window_row": None if gif_w is None else int(rows[gif_w])}
    (out / "drift.json").write_text(json.dumps({"meta": meta, "curves": res}, indent=1))

    # tables
    rows_t = []
    for lab, d in res.items():
        for name in ("true_noteleport", "true_teleport", "random", "persistent", "wall"):
            if name not in d:
                continue
            r = d[name]
            T = len(r["es"])
            row = {"model": lab, "set": name, "windows": r["windows"]}
            for h in STEPS_REPORT:
                if h <= T:
                    row[f"ES h{h}"] = r["es"][h - 1]
            row.update({f"copy h{T}": r["copy"][-1], f"in wall h{T}": r["in_wall"][-1],
                        f"spurious leap by h{T}": r["leap_cum"][-1], "off-manifold h10": r["offman"][min(9, T - 1)],
                        f"off-manifold h{T}": r["offman"][-1]})
            if name == "wall":
                row[f"push pred h{T}"], row[f"push true h{T}"] = r["push_pred"][-1], r["push_true"][-1]
            rows_t.append(row)
    ac.write_table(rows_t, tab_dir / f"drift_summary{SUFFIX}",
                   f"Open-loop imagination of the decision-rate teleport world models "
                   f"({'after one round of real-data correction: ' + ', '.join(sp for _, sp, _ in MODELS) if CORRECTED else 'epoch 10'}"
                   f") on VAL windows. ES = "
                   "energy score of the probe-decoded position (maze units; LeWM: plain error); in wall = decoded "
                   "position inside a wall cell; spurious leap = > 2 units in one decision without a true teleport "
                   "(cumulative share of rollouts); off-manifold = median distance of predicted latents to the nearest "
                   f"of {N_BANK} real TRAIN latents over the same for real VAL latents. Sets: recorded actions (without "
                   "/ with a teleport in the horizon); random, persistent (random direction held 10 decisions) and wall "
                   "push actions with true positions from OGBench's simulator (windows that teleport dropped). "
                   f"Simulator replay check: max error {sim_check:.4f}.")
    plt, INK, MUTED = figures(res, fig_dir)
    if gif:
        make_gifs(plt, maze, truth[gif_w], last[gif_w], gif, fig_dir, INK)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {fig_dir} | {tab_dir} | {out / 'drift.json'}", flush=True)


if __name__ == "__main__":
    main()
