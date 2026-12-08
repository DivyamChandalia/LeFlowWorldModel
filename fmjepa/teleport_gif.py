"""Goal-directed imagination GIFs of the teleport world models, before and after round 1 of real-data correction (the
user, 2026-12-08: "can we get new gifs with the finetuned models casue in the current gifs its going through the walls"
and "also show the goal in the gif"). Rules fixed here, before any model runs:

clip    OGBench's evaluation tasks whose oracle route takes a teleporter, in the order 1, 3, 4, 5, each with its
        final-check seeds (teleport_ac.seeds(task, 100, SEED_FINAL)) in order: the first episode of OGBench's oracle
        that takes teleporters (teleport_env's expert_naive: unit vector to the BFS subgoal, no noise, each action held
        5 env steps), reset exactly as the real-maze episodes, with exactly one teleport, landing at an exit other than
        the sealed (1,7), that reaches the goal within T_MAX = 100 decisions.
models  offline (LeWM TA5_lewm_lam0.13, seq-flow / DF seq-flow TA5_*_lam0.16) and corrected (the same + _ftdA, round 1
        of fmjepa/teleport_ft.py). Each gets the episode's start frame (rendered as the episodes, repeated over the 3
        history slots with zero history actions, as the actor-critic's imagined runs) and the oracle's recorded
        actions, open loop. Flows: M = 8 samples at K = 4 Euler steps; LeWM: its single prediction. Positions decoded
        by each model's RBF probe (as teleport_drift.py).
outputs paper/figs/v2/teleport/imagination_goal_{lewm,seqflow_k4,dfseqflow_k4}{,_ft}.{gif,png} (one per model, same
        clip and frames, for the README), imagination_goal{,_ft}.{pdf,png} (three panels), imagination_goal_compare.
        {pdf,png} (offline above, corrected below), OUT/clip.json (task, seed, actions, true path, every model's decoded
        samples, share of imagined positions inside a wall, closest approach to the goal).
SMOKE=1: smaller probe, 2 samples, outputs under OUT.
usage: teleport_gif.py OUT [--figs-only]   (--figs-only: redraw from OUT/clip.json, CPU)"""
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
import teleport_drift as td  # noqa: E402
import teleport_env as te  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from train import to_img  # noqa: E402

REPO = ROOT.parent
DEV, AMP, H, SMOKE = ac.DEV, ac.AMP, ac.H, ac.SMOKE
TASKS = (1, 3, 4, 5)
N_SEEDS = 100  # the clip search is simulator-only and cheap: the same clip in the smoke check
T_MAX = 100
M, K = (2 if SMOKE else 8), 4
SEED = 21
OFFLINE = [("LeWM", "lewm:TA5_lewm_lam0.13"), ("seq-flow K=4", "TA5_seqflow_lam0.16"),
           ("DF seq-flow K=4", "TA5_dfseqflow_lam0.16")]
SETS = {"": OFFLINE, "_ft": [(lab, spec + "_ftdA") for lab, spec in OFFLINE]}
SET_NAME = {"": "offline", "_ft": "after one round of real-data correction"}
GOAL_COL = "#F2B705"


def find_clip():
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    env = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=te.MAX_STEPS)
    u = env.unwrapped
    tried = 0
    for task in TASKS:
        for seed in ac.seeds(task, N_SEEDS, ac.SEED_FINAL):
            tried += 1
            np.random.seed(seed)  # as teleport_env._worker: OGBench draws the start noise and the exit from it
            env.reset(seed=seed, options=dict(task_id=task))
            maze = u.maze_map.copy()  # expert_naive's map: teleporters open
            start, goal = u.get_xy().copy(), np.asarray(u.cur_goal_xy, np.float64).copy()
            acts, P, exits, ok = [], [], [], False
            for _ in range(T_MAX):
                a = te.oracle_action(maze, u.get_xy(), goal)
                done = False
                for _ in range(te.REPEAT):
                    x0 = u.get_xy().copy()
                    _, _, term, trunc, info = env.step(a)
                    if np.linalg.norm(u.get_xy() - x0) > 2.0:
                        exits.append(int(np.linalg.norm(te.EXIT_XY - u.get_xy()[None], axis=1).argmin()))
                    if info.get("success", 0.0) > 0:
                        ok = True
                    if term or trunc:
                        done = True
                        break
                acts.append(np.asarray(a, np.float64))
                P.append(u.get_xy().copy())
                if done:
                    break
            if ok and len(exits) == 1 and exits[0] != 0:
                return {"task": task, "seed": int(seed), "start": start, "goal": goal, "acts": np.array(acts),
                        "truth": np.array(P), "exit": exits[0], "maze": np.asarray(maze), "tried": tried}
    raise SystemExit(f"no episode passes the clip rule in {tried} tried")


@torch.no_grad()
def rollout(wm, probe, z0, A, n_s, T):
    """z0 (1, H, D), A (1, T+H-1, 10) normalised actions -> decoded positions (n_s, T, 2)"""
    zh = z0.repeat_interleave(n_s, 0)
    At = torch.from_numpy(A.astype(np.float32)).to(DEV).repeat_interleave(n_s, 0)
    g = torch.Generator(device=DEV).manual_seed(SEED)
    P = []
    for h in range(T):
        noise = torch.randn(len(zh), H, zh.shape[-1], device=DEV, generator=g)
        with torch.autocast(**AMP):
            zn = wm.step(zh, At[:, h:h + H], noise).float()
        P.append(probe(zn).cpu().numpy())
        zh = torch.cat([zh[:, 1:], zn[:, None]], 1)
    return np.stack(P, 1).astype(np.float64)


JUMP = 2.0  # a step longer than this is a jump (a real decision moves <= 1.41 units; as teleport_drift.py)


def broken(P):
    """a path (T+1, 2) -> the same path with a NaN row after every jump (so the line breaks there), the index of each
    decision in it, and the jumps [(k, from, to)] (decision k -> k+1)"""
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    jumps = [(int(k), P[k], P[k + 1]) for k in np.flatnonzero(d > JUMP)]
    rows, idx = [], []
    for t in range(len(P)):
        if t > 0 and d[t - 1] > JUMP:
            rows.append([np.nan, np.nan])
        idx.append(len(rows))
        rows.append(P[t])
    return np.array(rows), np.array(idx), jumps


def arc(p, q, n=40):
    """a dotted-arc path from p to q: a quadratic Bezier bowed sideways by a quarter of the distance"""
    m, v = (p + q) / 2, q - p
    c = m + 0.25 * np.array([-v[1], v[0]])
    u = np.linspace(0, 1, n)[:, None]
    return (1 - u) ** 2 * p + 2 * (1 - u) * u * c + u ** 2 * q


def panel(a, maze, title, col, Pg, tr, goal, INK, plt):
    """one model's imagination on the maze with the goal; returns update(t) drawing decisions 0..t. Walking is a solid
    line; a jump (teleport, or an imagined leap) breaks it and shows as a dotted arc to a ring where it lands, drawn
    from the decision it happens"""
    td.draw_maze(a, maze, plt)
    a.plot([goal[0]], [goal[1]], marker="*", ms=15, color=GOAL_COL, mec=INK, mew=0.7, zorder=7, ls="")
    a.set_title(title, fontsize=9)
    S = Pg.shape[0]
    Pf = np.concatenate([np.repeat(tr[None, :1], S, 0), Pg], 1)  # every sample starts at the true start
    paths = [(tr, INK, 1.6, 1.0, 3)] + [(Pf[s_], col, 0.9, 0.45 if S > 1 else 0.8, 2) for s_ in range(S)]
    items = []
    for P, c, lw, al, z in paths:
        Q, idx, jumps = broken(P)
        ln, = a.plot([], [], color=c, lw=lw, alpha=al, zorder=z)
        js = []
        for k, p, q in jumps:
            A_ = arc(p, q)
            ar, = a.plot(A_[:, 0], A_[:, 1], color=c, lw=max(lw, 1.1), ls=(0, (1, 1.6)), alpha=min(1.0, al + 0.3),
                         zorder=z, visible=False)
            rg, = a.plot([q[0]], [q[1]], "o", ms=7, mfc="none", mec=c, mew=1.0, alpha=min(1.0, al + 0.3), zorder=z,
                         visible=False)
            js.append((k, ar, rg))
        items.append((Q, idx, ln, js))
    pt, = a.plot([], [], "o", color=INK, ms=6, zorder=4)
    dots, = a.plot([], [], "o", color=col, ms=5.5, mec="white", mew=0.6, zorder=5)

    def update(t):
        for Q, idx, ln, js in items:
            ln.set_data(Q[:idx[t] + 1, 0], Q[:idx[t] + 1, 1])
            for k, ar, rg in js:
                ar.set_visible(t >= k + 1)
                rg.set_visible(t >= k + 1)
        pt.set_data([tr[t, 0]], [tr[t, 1]])
        dots.set_data(Pf[:, t, 0], Pf[:, t, 1])
    return update


def legend(fig, INK, ncol):
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=INK, marker="o", ms=4), Line2D([], [], color="#888", marker="o", ls="", ms=4),
                Line2D([], [], color="#888", ls=(0, (1, 1.6)), marker="o", ms=5, mfc="none", markevery=[-1]),
                Line2D([], [], color=GOAL_COL, marker="*", ls="", ms=9, mec=INK, mew=0.5),
                Line2D([], [], color="#8A5CC7", ls="--"), Line2D([], [], color="#C0392B", marker="o", ls="", alpha=0.4)],
               ["true path", "imagined (probe-decoded)", "jump, lands at the ring", "goal", "teleporter",
                "sealed trap exit"], loc="lower center", ncol=ncol, fontsize=7, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=0.8)


def title(lab, suf, S):
    return f"{td.TITLE[lab]}{', corrected' if suf else ''}: {'deterministic' if S == 1 else f'{S} imagined samples'}"


def figures(clip, samples, fig_dir):
    from matplotlib.animation import FuncAnimation, PillowWriter
    plt, INK, _ = td.style()
    maze, goal = clip["maze"], clip["goal"]
    tr = np.concatenate([clip["start"][None], clip["truth"]], 0)
    T = len(clip["truth"])
    hold = 15
    cap = f"task {clip['task']}: OGBench oracle's actions, open loop"
    for suf, models in SETS.items():
        for lab, _ in models:
            Pg = samples[suf][lab]
            fig, a = plt.subplots(figsize=(3.9, 3.7))
            update = panel(a, maze, title(lab, suf, len(Pg)), td.COL[lab.split(" K=")[0]], Pg, tr, goal, INK, plt)
            txt = a.text(0.5, -0.04, "", transform=a.transAxes, ha="center", va="top", fontsize=8, color=INK)
            legend(fig, INK, 3)
            fig.tight_layout(rect=(0, 0.12, 1, 1))

            def frame(f, update=update, txt=txt):
                t = min(f, T)
                update(t)
                txt.set_text(f"{cap}: decision {t} / {T}")
                return []
            anim = FuncAnimation(fig, frame, frames=T + 1 + hold, blit=False)
            anim.save(str(fig_dir / f"imagination_goal_{td.SLUG[lab]}{suf}.gif"), writer=PillowWriter(fps=10), dpi=100)
            frame(T)
            fig.savefig(fig_dir / f"imagination_goal_{td.SLUG[lab]}{suf}.png", dpi=150)
            plt.close(fig)
        fig, ax = plt.subplots(1, len(models), figsize=(3.7 * len(models), 3.6))
        for a, (lab, _) in zip(ax, models):
            Pg = samples[suf][lab]
            panel(a, maze, title(lab, suf, len(Pg)), td.COL[lab.split(" K=")[0]], Pg, tr, goal, INK, plt)(T)
        legend(fig, INK, 5)
        fig.suptitle(f"{cap}, the same start frame for every model ({SET_NAME[suf]})", fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"imagination_goal{suf}.{ext}")
        plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(11.1, 7.0))
    for r, (suf, models) in enumerate(SETS.items()):
        for c, (lab, _) in enumerate(models):
            Pg = samples[suf][lab]
            panel(ax[r, c], maze, title(lab, suf, len(Pg)), td.COL[lab.split(" K=")[0]], Pg, tr, goal, INK, plt)(T)
    legend(fig, INK, 5)
    fig.suptitle(f"{cap}: offline models (top) and after one round of real-data correction (bottom)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"imagination_goal_compare.{ext}")
    plt.close(fig)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "--figs-only" in sys.argv:  # redraw every GIF / still from OUT/clip.json (no models, no GPU)
        c = json.loads((out / "clip.json").read_text())
        clip = {"task": c["task"], "start": np.array(c["start"]), "goal": np.array(c["goal"]),
                "truth": np.array(c["truth"]), "maze": np.asarray(td.make_env().maze_map)}
        figures(clip, {s_: {lab: np.array(P) for lab, P in d.items()} for s_, d in c["samples"].items()}, fig_dir)
        print(f"figures redrawn from {out / 'clip.json'} -> {sorted(p.name for p in fig_dir.glob('imagination_goal*'))}",
              flush=True)
        return
    t0 = time.time()
    torch.manual_seed(0)
    clip = find_clip()
    frames, sxy, gxy, _ = te.render_starts([(clip["task"], clip["seed"])])
    assert np.allclose(sxy[0], clip["start"], atol=1e-5) and np.allclose(gxy[0], clip["goal"], atol=1e-5), \
        (sxy[0], clip["start"], gxy[0], clip["goal"])
    T = len(clip["truth"])
    print(f"clip: task {clip['task']} seed {clip['seed']} ({clip['tried']} episodes tried), {T} decisions, exit "
          f"{clip['exit']}, start {clip['start'].round(2)} goal {clip['goal'].round(2)} | {time.time() - t0:.0f}s",
          flush=True)
    data = LeWMTeleport(H, workers=0)
    tr_px = data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as ksel / drift
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    mu, sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    a_zero = (np.zeros(10) - mu) / sd
    A = np.concatenate([np.repeat(a_zero[None], H - 1, 0),
                        (np.tile(np.clip(clip["acts"], -1, 1), (1, te.REPEAT)) - mu) / sd], 0)[None]
    fr = torch.from_numpy(frames).to(DEV).permute(0, 3, 1, 2)
    samples, stats = {}, {}
    for suf, models in SETS.items():
        samples[suf], stats[suf] = {}, {}
        for lab, spec in models:
            t1 = time.time()
            wm = ac.load_wm(spec, data)
            if lab != "LeWM":
                wm.m.K_pred = K
            krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
            probe = ac.FastProbe(krr)
            with torch.no_grad(), torch.autocast(**AMP):
                z0 = wm.encode(to_img(fr, DEV, size=112)).float()
            P = rollout(wm, probe, z0[:, None].repeat(1, H, 1), A, 1 if lab == "LeWM" else M, T)
            samples[suf][lab] = P
            dg = np.linalg.norm(P - clip["goal"], axis=-1)
            stats[suf][lab] = {"spec": spec, "samples": len(P), "in_wall": float(td.in_wall(P, clip["maze"]).mean()),
                               "closest_to_goal": float(dg.min(1).mean()), "reaches_goal": float((dg.min(1) <= ac.GOAL_R).mean()),
                               "final_error": float(np.linalg.norm(P[:, -1] - clip["truth"][-1], axis=-1).mean())}
            print(f"[{lab}{suf}] {spec}: in wall {stats[suf][lab]['in_wall']:.3f} | reaches goal "
                  f"{stats[suf][lab]['reaches_goal']:.2f} | final error {stats[suf][lab]['final_error']:.2f} | "
                  f"{time.time() - t1:.0f}s", flush=True)
            del wm
            torch.cuda.empty_cache()
    true_in_wall = float(td.in_wall(clip["truth"], clip["maze"]).mean())
    (out / "clip.json").write_text(json.dumps({
        "rule": __doc__.split("clip    ")[1].split("models  ")[0].strip(), "task": clip["task"], "seed": clip["seed"],
        "exit": clip["exit"], "start": clip["start"].tolist(), "goal": clip["goal"].tolist(),
        "actions": clip["acts"].tolist(), "truth": clip["truth"].tolist(), "true_in_wall": true_in_wall, "K": K, "M": M,
        "stats": stats, "samples": {s: {lab: P.tolist() for lab, P in d.items()} for s, d in samples.items()}}, indent=1))
    figures(clip, samples, fig_dir)
    print(f"done in {time.time() - t0:.0f}s: {sorted(p.name for p in fig_dir.glob('imagination_goal*'))}", flush=True)


if __name__ == "__main__":
    main()
