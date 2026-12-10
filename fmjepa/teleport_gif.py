"""Goal-directed imagination GIFs of the teleport world models, before and after round 1 of real-data correction (the
user, 2026-12-08: "can we get new gifs with the finetuned models casue in the current gifs its going through the walls"
and "also show the goal in the gif"). Rules fixed here, before any model runs:

clip    for each of OGBench's evaluation tasks whose oracle route takes a teleporter, in the order 1, 3, 4, 5, its
        final-check seeds (teleport_ac.seeds(task, 100, SEED_FINAL)) in order: the first episode of OGBench's oracle
        that takes teleporters (teleport_env's expert_naive: unit vector to the BFS subgoal, no noise, each action held
        5 env steps), reset exactly as the real-maze episodes, with exactly one teleport, landing at an exit other than
        the sealed (1,7), that reaches the goal within T_MAX = 100 decisions. The first N_CLIPS = 3 tasks with such an
        episode are shown, in that order (the user, 2026-12-08: "have it be three tasks so first this current task then
        the next task then the next task and then it loops back"); task 1's clip is the single clip of job brook-2.
models  offline (LeWM TA5_lewm_lam0.13, seq-flow / DF seq-flow TA5_*_lam0.16) and corrected (the same + _ftdA, round 1
        of fmjepa/teleport_ft.py). Each gets the episode's start frame (rendered as the episodes, repeated over the 3
        history slots with zero history actions, as the actor-critic's imagined runs) and the oracle's recorded
        actions, open loop. Flows: M = 8 samples at K = 4 Euler steps; LeWM: its single prediction. Positions decoded
        by each model's RBF probe (as teleport_drift.py).
outputs paper/figs/v2/teleport/imagination_goal{,_ft}.gif (offline / corrected: the three models side by side with
        one legend, the clips one after another, then it loops; the user: "the entire thing can be one gif with 1
        legend"; the corrected one is the README's), imagination_goal{,_ft}.{pdf,png} (tasks x models, last frames),
        imagination_goal_compare_task<t>.{pdf,png} (offline above, corrected below; the first clip's also as
        imagination_goal_compare), OUT/clip.json (per clip: task, seed, actions, true path, every model's decoded
        samples, share of imagined positions inside a wall, closest approach to the goal).
SMOKE=1: smaller probe, 2 samples, outputs under OUT.
usage: teleport_gif.py OUT [--figs-only | --paper-only | --paper-seed]   (redraw every figure / only the paper's still
from OUT/clip.json, CPU; --paper-seed: redraw the paper still's flow samples with the noise seed chosen by paper_seed's
rule, GPU)"""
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


N_CLIPS = 3
PAPER_TASKS = (1, 3)  # the paper's compact still (imagination_goal_paper)


def find_clips():
    import gymnasium
    import ogbench.locomaze  # noqa: F401  (registers pointmaze-teleport-v0)
    env = gymnasium.make("pointmaze-teleport-v0", max_episode_steps=te.MAX_STEPS)
    u = env.unwrapped
    clips = []
    for task in TASKS:
        tried = 0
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
                clips.append({"task": task, "seed": int(seed), "start": start, "goal": goal, "acts": np.array(acts),
                              "truth": np.array(P), "exit": exits[0], "maze": np.asarray(maze), "tried": tried})
                break
        if len(clips) == N_CLIPS:
            return clips
    raise SystemExit(f"only {len(clips)} tasks have an episode that passes the clip rule")


@torch.no_grad()
def rollout(wm, probe, z0, A, n_s, T, seed=SEED):
    """z0 (1, H, D), A (1, T+H-1, 10) normalised actions -> decoded positions (n_s, T, 2); seed: the noise generator's"""
    zh = z0.repeat_interleave(n_s, 0)
    At = torch.from_numpy(A.astype(np.float32)).to(DEV).repeat_interleave(n_s, 0)
    g = torch.Generator(device=DEV).manual_seed(seed)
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


def panel(a, maze, title, col, Pg, tr, goal, INK, plt, al_samples=None, bold=(), title_fs=9, truth_below=False):
    """one model's imagination on the maze with the goal; returns update(t) drawing decisions 0..t. Walking is a solid
    line; a jump (teleport, or an imagined leap) breaks it and shows as a dotted arc to a ring where it lands, drawn
    from the decision it happens. al_samples: opacity of the samples (default 0.45, or 0.8 for one); bold: samples drawn
    thicker and opaque (fmjepa/teleport_view.py: the ones whose views are shown); truth_below: the true path drawn
    wider and under the samples, so samples that follow it (and reach the goal) stay visible (the paper still)"""
    td.draw_maze(a, maze, plt)
    a.plot([goal[0]], [goal[1]], marker="*", ms=15, color=GOAL_COL, mec=INK, mew=0.7, zorder=4.5 if truth_below else 7,
           ls="")
    a.set_title(title, fontsize=title_fs)
    S = Pg.shape[0]
    Pf = np.concatenate([np.repeat(tr[None, :1], S, 0), Pg], 1)  # every sample starts at the true start
    al0 = al_samples if al_samples is not None else (0.45 if S > 1 else 0.8)
    paths = [(tr, INK, 2.4, 1.0, 1.5) if truth_below else (tr, INK, 1.6, 1.0, 3)] + [(Pf[s_], col, 1.6, 0.95, 2.5) if s_ in bold else (Pf[s_], col, 0.9, al0, 2)
                                        for s_ in range(S)]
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


def legend(fig, INK, ncol, fs=6.5, open_exit=False):
    """open_exit: also label the two open exits (the paper still; the GIFs keep their six entries)"""
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=INK, marker="o", ms=3), Line2D([], [], color="#888", marker="o", ls="", ms=3),
          Line2D([], [], color="#888", ls=(0, (1, 1.6)), marker="o", ms=4, mfc="none", markevery=[-1]),
          Line2D([], [], color=GOAL_COL, marker="*", ls="", ms=7, mec=INK, mew=0.5),
          Line2D([], [], color="#8A5CC7", ls="--")]
    labs = ["true path", "imagined (probe-decoded)", "jump, lands at the ring", "goal", "teleporter"]
    if open_exit:
        hs.append(Line2D([], [], color="#8A5CC7", marker="o", ls="", alpha=0.4))
        labs.append("open exit")
    hs.append(Line2D([], [], color="#C0392B", marker="o", ls="", alpha=0.4))
    labs.append("trap exit")
    fig.legend(hs, labs, loc="lower center", ncol=ncol, fontsize=fs, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.5, columnspacing=1.0, handletextpad=0.5)


def title(lab, suf, S):
    return f"{td.TITLE[lab]}{', fine-tuned' if suf else ''}: {'deterministic' if S == 1 else f'{S} imagined samples'}"


def col_of(lab):
    return td.COL[lab.split(" K=")[0]]


def trpath(c):
    return np.concatenate([c["start"][None], c["truth"]], 0)


def make_gif(clips, suf, models, path, INK, plt):
    """the three models side by side, one legend below, the clips one after another; the GIF loops. Laid out once on
    the first clip (frames are saved at the figure size, so everything must sit inside it); each clip switch rebuilds
    the panels in place"""
    from matplotlib.animation import FuncAnimation, PillowWriter
    hold, n = 15, len(clips)
    fig, ax = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.55))
    st = {"ci": None, "ups": None}

    def show(ci):
        c = clips[ci]
        st["ups"] = []
        for a, (lab, _) in zip(ax, models):
            a.cla()
            Pg = c["samples"][suf][lab]
            st["ups"].append(panel(a, c["maze"], title(lab, suf, len(Pg)), col_of(lab), Pg, trpath(c), c["goal"], INK,
                                   plt))
        st["ci"] = ci
    show(0)
    legend(fig, INK, 6)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=0.6)
    txt = fig.text(0.5, min(a.get_position().y0 for a in ax) - 0.012, "", ha="center", va="top", fontsize=8, color=INK)
    seq = [(ci, min(f, len(c["truth"]))) for ci, c in enumerate(clips) for f in range(len(c["truth"]) + 1 + hold)]

    def frame(k):
        ci, t = seq[k]
        if st["ci"] != ci:
            show(ci)
        for up in st["ups"]:
            up(t)
        c = clips[ci]
        txt.set_text(f"task {c['task']} ({ci + 1}/{n}): OGBench oracle's actions, open loop, the same start frame for "
                     f"every model: decision {t} / {len(c['truth'])}")
        return []
    FuncAnimation(fig, frame, frames=len(seq), blit=False).save(str(path), writer=PillowWriter(fps=10), dpi=100)
    plt.close(fig)


def paper_still(clips, fig_dir, plt, INK):
    """compact still for the paper: two tasks (rows) x the offline models (columns), drawn at its printed size (6.3 in
    wide, so the text prints at its font size): model names as column headers, tasks as row labels, one legend"""
    pc = [c for c in clips if c["task"] in PAPER_TASKS]
    models = SETS[""]
    fig, ax = plt.subplots(len(pc), len(models), figsize=(6.3, 1.65 * len(pc) + 0.5), squeeze=False)
    for r, c in enumerate(pc):
        for k, (lab, _) in enumerate(models):
            Pg = c["samples"][""][lab]
            panel(ax[r, k], c["maze"], lab.split(" K=")[0] if r == 0 else "", col_of(lab), Pg, trpath(c), c["goal"],
                  INK, plt, truth_below=True)(len(c["truth"]))
        ax[r, 0].text(-0.03, 0.5, f"task {c['task']}", transform=ax[r, 0].transAxes, rotation=90, ha="right",
                      va="center", fontsize=9, color=INK)
    legend(fig, INK, 4, fs=7.5, open_exit=True)
    fig.tight_layout(rect=(0.01, 0.12, 1, 1), w_pad=0.4, h_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"imagination_goal_paper.{ext}")
    plt.close(fig)


def figures(clips, fig_dir):
    """clips: [{task, start, goal, truth, maze, samples: {suffix: {label: (S, T, 2)}}}]"""
    plt, INK, _ = td.style()
    n = len(clips)
    for suf, models in SETS.items():
        make_gif(clips, suf, models, fig_dir / f"imagination_goal{suf}.gif", INK, plt)
        # still: tasks x models, last frames
        fig, ax = plt.subplots(n, len(models), figsize=(3.4 * len(models), 3.2 * n), squeeze=False)
        for r, c in enumerate(clips):
            for k, (lab, _) in enumerate(models):
                Pg = c["samples"][suf][lab]
                panel(ax[r, k], c["maze"], f"task {c['task']}: {td.TITLE[lab]}", col_of(lab), Pg, trpath(c), c["goal"],
                      INK, plt)(len(c["truth"]))
        legend(fig, INK, 6)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"imagination_goal{suf}.{ext}")
        plt.close(fig)
    paper_still(clips, fig_dir, plt, INK)
    # offline above, corrected below, one figure per task (the first also as imagination_goal_compare)
    for i, c in enumerate(clips):
        fig, ax = plt.subplots(2, 3, figsize=(10.2, 6.8))
        for r, (suf, models) in enumerate(SETS.items()):
            for k, (lab, _) in enumerate(models):
                Pg = c["samples"][suf][lab]
                panel(ax[r, k], c["maze"], title(lab, suf, len(Pg)), col_of(lab), Pg, trpath(c), c["goal"], INK,
                      plt)(len(c["truth"]))
        legend(fig, INK, 6)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"imagination_goal_compare_task{c['task']}.{ext}")
            if i == 0:
                fig.savefig(fig_dir / f"imagination_goal_compare.{ext}")
        plt.close(fig)


PAPER_SEEDS = 4 if SMOKE else 100  # noise seeds tried for the paper still, from SEED on


def load_clips(path, maze):
    return [{"task": c["task"], "seed": c["seed"], "start": np.array(c["start"]), "goal": np.array(c["goal"]),
             "truth": np.array(c["truth"]), "acts": np.array(c["actions"]), "maze": maze,
             "samples": {s_: {lab: np.array(P) for lab, P in d.items()} for s_, d in c["samples"].items()}}
            for c in json.loads(path.read_text())["clips"]]


def exits_landed(P, start):
    """samples (S, T, 2) -> the set of exits some sample's jump lands on (landing point within pe.VALID_R of it)"""
    got = set()
    for s_ in range(len(P)):
        for _, _, q in broken(np.concatenate([np.asarray(start)[None], P[s_]], 0))[2]:
            d = np.linalg.norm(pe.EXIT_XY - q[None], axis=1)
            if d.min() <= pe.VALID_R:
                got.add(int(d.argmin()))
    return got


def paper_seed(out, fig_dir):
    """the paper still's noise seed (the user, 2026-12-10: "cherry pick a noise sample that ends up at goal", then "make
    it so that all exits are sampled"). Rule, fixed here before any rollout: the first seed from SEED on with which each
    flow model (offline set), in each paper task, has at least one of its M samples that reaches the goal (within
    ac.GOAL_R of it, as clip.json's reaches_goal) and samples landing on each of the three exits (a jump, as broken(),
    whose landing point is within pe.VALID_R of the exit, as the paper's "on a real exit"). Same
    clips, start frames, oracle actions, K and M as clip.json; only the noise seed changes (LeWM is deterministic: its
    rollout is kept). Reports how many of the PAPER_SEEDS seeds tried pass, and checks that seed SEED reproduces
    clip.json's samples. Writes OUT/clip_paper.json, every seed's samples to OUT/paper_seed_draws.npz (a later rule can be
    applied on the CPU) and the paper still."""
    maze = np.asarray(td.make_env().maze_map)
    clips = [c for c in load_clips(out / "clip.json", maze) if c["task"] in PAPER_TASKS]
    frames, sxy, gxy, _ = te.render_starts([(c["task"], c["seed"]) for c in clips])
    for i, c in enumerate(clips):
        assert np.allclose(sxy[i], c["start"], atol=1e-5) and np.allclose(gxy[i], c["goal"], atol=1e-5), c["task"]
    data = LeWMTeleport(H, workers=0)
    tr_px = data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as main()
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    mu, sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    a_zero = (np.zeros(10) - mu) / sd
    fr = torch.from_numpy(frames).to(DEV).permute(0, 3, 1, 2)
    seeds = list(range(SEED, SEED + PAPER_SEEDS))
    draws, ok, cover = {}, {}, {}  # (lab, task, seed) -> samples (M, T, 2) / passes the rule / exits landed on
    for lab, spec in SETS[""]:
        if lab == "LeWM":
            continue
        t1 = time.time()
        wm = ac.load_wm(spec, data)
        wm.m.K_pred = K
        krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
        probe = ac.FastProbe(krr)
        with torch.no_grad(), torch.autocast(**AMP):
            z0 = wm.encode(to_img(fr, DEV, size=112)).float()
        for i, c in enumerate(clips):
            A = np.concatenate([np.repeat(a_zero[None], H - 1, 0),
                                (np.tile(np.clip(c["acts"], -1, 1), (1, te.REPEAT)) - mu) / sd], 0)[None]
            for sd_ in seeds:
                P = rollout(wm, probe, z0[i:i + 1, None].repeat(1, H, 1), A, M, len(c["truth"]), seed=sd_)
                draws[lab, c["task"], sd_] = P
                goal = bool((np.linalg.norm(P - c["goal"], axis=-1).min(1) <= ac.GOAL_R).any())
                ex = exits_landed(P, c["start"])
                cover[lab, c["task"], sd_] = ex
                ok[lab, c["task"], sd_] = goal and ex == {0, 1, 2}
            ref = c["samples"][""][lab]
            if not SMOKE:
                print(f"[{lab}] task {c['task']}: seed {SEED} vs clip.json, max |diff| "
                      f"{np.abs(draws[lab, c['task'], SEED] - ref).max():.2e}", flush=True)
            print(f"[{lab}] task {c['task']}: seeds with a goal-reaching sample and all three exits "
                  f"{sum(ok[lab, c['task'], x] for x in seeds)} / {len(seeds)}; with all three exits "
                  f"{sum(cover[lab, c['task'], x] == {0, 1, 2} for x in seeds)}", flush=True)
        print(f"[{lab}] {spec} | {time.time() - t1:.0f}s", flush=True)
        del wm
        torch.cuda.empty_cache()
    flows = [lab for lab, _ in SETS[""] if lab != "LeWM"]
    passing = [x for x in seeds if all(ok[lab, c["task"], x] for lab in flows for c in clips)]
    print(f"seeds passing the rule: {len(passing)} / {len(seeds)}; first: {passing[0] if passing else None}", flush=True)
    if not passing and not SMOKE:
        raise SystemExit("no seed passes the rule")
    chosen = passing[0] if passing else seeds[0]  # SMOKE (2 samples, 4 seeds) checks the pipeline, not the rule
    np.savez_compressed(out / "paper_seed_draws.npz", **{f"{lab}|{t}|{x}": P for (lab, t, x), P in draws.items()})
    for c in clips:
        for lab in flows:
            c["samples"][""][lab] = draws[lab, c["task"], chosen]
    (out / "clip_paper.json").write_text(json.dumps({
        "rule": paper_seed.__doc__.split("Rule, fixed")[1].split("Reports")[0].strip(), "K": K, "M": M,
        "seeds_tried": [seeds[0], seeds[-1]], "seeds_passing": passing, "noise_seed": chosen,
        "exits_landed": {f"{lab}|{c['task']}": sorted(cover[lab, c["task"], chosen]) for lab in flows for c in clips},
        "clips": [{"task": c["task"], "seed": c["seed"], "start": c["start"].tolist(), "goal": c["goal"].tolist(),
                   "actions": c["acts"].tolist(), "truth": c["truth"].tolist(),
                   "samples": {"": {lab: P.tolist() for lab, P in c["samples"][""].items()}}} for c in clips]},
        indent=1))
    plt, INK, _ = td.style()
    paper_still(clips, fig_dir, plt, INK)
    print(f"noise seed {chosen}: wrote {out / 'clip_paper.json'} and {fig_dir}/imagination_goal_paper.{{pdf,png}}",
          flush=True)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if "--figs-only" in sys.argv or "--paper-only" in sys.argv:  # redraw from OUT/clip.json (no models, no GPU);
        # --paper-only: the paper's still only
        maze = np.asarray(td.make_env().maze_map)
        clips = [{"task": c["task"], "start": np.array(c["start"]), "goal": np.array(c["goal"]),
                  "truth": np.array(c["truth"]), "maze": maze,
                  "samples": {s_: {lab: np.array(P) for lab, P in d.items()} for s_, d in c["samples"].items()}}
                 for c in json.loads((out / "clip.json").read_text())["clips"]]
        if "--paper-only" in sys.argv:  # the paper still: from clip_paper.json (its chosen noise seed) when it exists
            plt, INK, _ = td.style()
            if (out / "clip_paper.json").exists():
                clips = load_clips(out / "clip_paper.json", maze)
            paper_still(clips, fig_dir, plt, INK)
        else:
            figures(clips, fig_dir)
        print(f"figures redrawn from {out / 'clip.json'} -> {sorted(p.name for p in fig_dir.glob('imagination_goal*'))}",
              flush=True)
        return
    if "--paper-seed" in sys.argv:
        paper_seed(out, fig_dir)
        return
    t0 = time.time()
    torch.manual_seed(0)
    clips = find_clips()
    frames, sxy, gxy, _ = te.render_starts([(c["task"], c["seed"]) for c in clips])
    for i, c in enumerate(clips):
        assert np.allclose(sxy[i], c["start"], atol=1e-5) and np.allclose(gxy[i], c["goal"], atol=1e-5), \
            (c["task"], sxy[i], c["start"], gxy[i], c["goal"])
        print(f"clip {i + 1}: task {c['task']} seed {c['seed']} ({c['tried']} episodes tried), {len(c['truth'])} "
              f"decisions, exit {c['exit']}, start {c['start'].round(2)} goal {c['goal'].round(2)}", flush=True)
        c["samples"], c["stats"] = {suf: {} for suf in SETS}, {suf: {} for suf in SETS}
    data = LeWMTeleport(H, workers=0)
    tr_px = data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as ksel / drift
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    mu, sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    a_zero = (np.zeros(10) - mu) / sd
    fr = torch.from_numpy(frames).to(DEV).permute(0, 3, 1, 2)
    for suf, models in SETS.items():
        for lab, spec in models:
            t1 = time.time()
            wm = ac.load_wm(spec, data)
            if lab != "LeWM":
                wm.m.K_pred = K
            krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
            probe = ac.FastProbe(krr)
            with torch.no_grad(), torch.autocast(**AMP):
                z0 = wm.encode(to_img(fr, DEV, size=112)).float()
            for i, c in enumerate(clips):
                A = np.concatenate([np.repeat(a_zero[None], H - 1, 0),
                                    (np.tile(np.clip(c["acts"], -1, 1), (1, te.REPEAT)) - mu) / sd], 0)[None]
                P = rollout(wm, probe, z0[i:i + 1, None].repeat(1, H, 1), A, 1 if lab == "LeWM" else M, len(c["truth"]))
                c["samples"][suf][lab] = P
                dg = np.linalg.norm(P - c["goal"], axis=-1)
                c["stats"][suf][lab] = {"spec": spec, "samples": len(P), "in_wall": float(td.in_wall(P, c["maze"]).mean()),
                                        "closest_to_goal": float(dg.min(1).mean()),
                                        "reaches_goal": float((dg.min(1) <= ac.GOAL_R).mean()),
                                        "final_error": float(np.linalg.norm(P[:, -1] - c["truth"][-1], axis=-1).mean())}
                r = c["stats"][suf][lab]
                print(f"[{lab}{suf}] task {c['task']}: in wall {r['in_wall']:.3f} | reaches goal {r['reaches_goal']:.2f} | "
                      f"final error {r['final_error']:.2f}", flush=True)
            print(f"[{lab}{suf}] {spec} | {time.time() - t1:.0f}s", flush=True)
            del wm
            torch.cuda.empty_cache()
    (out / "clip.json").write_text(json.dumps({
        "rule": __doc__.split("clip    ")[1].split("models  ")[0].strip(), "K": K, "M": M,
        "clips": [{"task": c["task"], "seed": c["seed"], "exit": c["exit"], "start": c["start"].tolist(),
                   "goal": c["goal"].tolist(), "actions": c["acts"].tolist(), "truth": c["truth"].tolist(),
                   "true_in_wall": float(td.in_wall(c["truth"], c["maze"]).mean()), "stats": c["stats"],
                   "samples": {s_: {lab: P.tolist() for lab, P in d.items()} for s_, d in c["samples"].items()}}
                  for c in clips]}, indent=1))
    figures(clips, fig_dir)
    print(f"done in {time.time() - t0:.0f}s: {sorted(p.name for p in fig_dir.glob('imagination_goal*'))}", flush=True)


if __name__ == "__main__":
    main()
