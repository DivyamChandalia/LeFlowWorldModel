"""Route choice in imagination: does the world model value a risky teleporter shortcut correctly against a safe detour?
(the user, 2026-12-07, after the actor-critic could not show the advantage of the flow models: "Ok test this")

Why: the actor-critic exploited the models' wall errors (imagined agents walk out of the sealed room), so it never had to
learn the teleporter's risk. Here nothing is optimised: two fixed routes are run inside each frozen world model, and the
model only has to predict how often each route reaches the goal. The routes are OGBench's oracle expert
(fmjepa/teleport_env.py), the policy that collected the training data, which follows the maze map and never pushes into
walls:
  teleport route  expert_naive: the BFS treats the teleporter cells as corridor (walks in whenever that is shortest)
  detour          expert_avoid: the teleporter cells walled off (never teleports)
Ground truth = the experts' real episodes already run by the actor-critic job (v2/runs/teleport_ac/experts.json: OGBench's
5 tasks x 100 episodes, the final-check seeds). On tasks 1, 3, 4, 5 the teleport route is fast but reaches the goal only
~47-49% of the time (trapped ~50%: after landing at (6,1) its path re-enters the (5,1) teleporter, so the risk compounds);
the detour reaches it 95-100% of the time but takes 51-96 decisions. So with a short budget only the gamble can succeed,
with a long one the detour is better. Task 2: neither route teleports (control).

Imagination (per model, per route): the same 500 starts as the real episodes (their reset states and first frames,
teleport_env.render_starts; checked against the recorded start / goal positions), 3 copies of the start latent as history
and zero history actions (as the actor-critic's imagined runs), then up to T_MAX = 200 decisions: the oracle's action from
the position the model's own RBF probe decodes from the current latent (KRR on the same 8,000 TRAIN frames as the K
selection / drift analysis), executed as the 10-d held action. A rollout ends when the decoded position is within 1 unit of
the goal (OGBench's point-maze tolerance). Real success is checked every env step, imagined success every decision (at
most one decision apart). Models (decision-rate data, epoch 10):
  LeWM (TA5_lewm_lam0.13): one rollout per start (deterministic)
  LeWM + Gaussian noise: LeWM's prediction plus N(0, sigma^2) per latent dimension, sigma = the std of LeWM's one-step
      residuals on N_RES random VAL windows (unimodal noise around one predicted future); N_S rollouts per start
  seq-flow, DF seq-flow (TA5_*seqflow_lam0.16) at K = 2 (the selection rule's choice) and K = 4: N_S rollouts per start

Decision rule and scores (fixed here, before any result):
  for task t in (1, 3, 4, 5) and budget B in 5, 10, ..., 200 decisions: predicted success of a route = share of its
  rollouts within 1 unit of the goal by decision B (mean over starts and samples); the model picks the route with the
  higher prediction (equal predictions: either, scored as the mean of the two). True success = the share of real episodes
  successful by decision B.
  - regret = best true success - true success of the pick; mean over all (task, budget) pairs
  - decision accuracy = share of correct picks over the decisive pairs (true successes differ by more than MARGIN = 0.1)
  - value error = mean |predicted - true success| over the 5 tasks, both routes and all budgets
  95% intervals: bootstrap over the starts of each task (the real episodes held fixed).
  Also reported: predicted vs true trapped / teleport rates and where the first imagined jump lands.
POST HOC (added after these results, the user's go-ahead 2026-12-07; job syrup-village's choice score hardly separated the
models because the detour wins whenever the budget allows it): choose by expected discounted success E[gamma^T 1(goal)],
as an RL return values a route, gamma = 0.995 (the actor-critic's discount) and a sweep (discounted()).
Outputs: OUT/route.json, v2/paper_data/teleport/route_{choice,tasks,curves,discounted,discounted_values}.{csv,md},
paper/figs/v2/teleport/route_{curves,choice,discounted}.{pdf,png}. SMOKE=1: tiny sizes, tables / figures under OUT.
--figs-only: tables and figures again from OUT/route.json (no models).
usage: teleport_route.py OUT [--figs-only]   (through teleport_route_run.py: the start renderer is a spawned process)
env: FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train FMJEPA_CKPT STABLEWM_HOME"""
import json
import math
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
import teleport_env as te  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from train import to_img  # noqa: E402

REPO = ROOT.parent
DEV, AMP, H, SMOKE = ac.DEV, ac.AMP, ac.H, ac.SMOKE
TASKS, DECIDE_TASKS = ac.TASKS, (1, 3, 4, 5)
N_START = 2 if SMOKE else 100  # starts per task (the experts' final-check seeds, in order)
N_S = 2 if SMOKE else 16  # rollouts per start for the stochastic models
T_MAX = 12 if SMOKE else 200  # decisions (OGBench's 1000-step limit)
BUDGETS = np.arange(2, T_MAX + 1, 2) if SMOKE else np.arange(5, T_MAX + 1, 5)
MARGIN = 0.1
N_RES = 256 if SMOKE else 4096
N_BOOT = 200 if SMOKE else 2000
BATCH = 8192
GOAL_R = ac.GOAL_R
EXPERTS = REPO / "v2/runs/teleport_ac/experts.json"
MODELS = [("LeWM", "lewm:TA5_lewm_lam0.13", [None]), ("seq-flow", "TA5_seqflow_lam0.16", [2, 4]),
          ("DF seq-flow", "TA5_dfseqflow_lam0.16", [2, 4])]
NOISY = "LeWM + Gaussian noise"
ROUTES = {"expert_naive": "teleport route", "expert_avoid": "detour"}
COL = {"LeWM": "#2A78D6", NOISY: "#7FAEE6", "seq-flow K=2": "#EB6834", "seq-flow K=4": "#A8431A",
       "DF seq-flow K=2": "#1BAF7A", "DF seq-flow K=4": "#0E7A52"}
LS = {"LeWM": "-", NOISY: ":", "seq-flow K=2": "-", "seq-flow K=4": "--", "DF seq-flow K=2": "-", "DF seq-flow K=4": "--"}
EXIT_LAB = ("(1,7)", "(6,1)", "(6,10)", "none")
GAMMAS = (0.95, 0.98, 0.99, 0.995, 0.999, 1.0)  # post-hoc discounted analysis (discounted())
GAMMA_MAIN = ac.GAMMA  # 0.995, the actor-critic's discount per decision
DIRS4 = ((-1, 0), (0, -1), (1, 0), (0, 1))  # the neighbour order of teleport_env.oracle_action


# ----------------------------------------------------------------------------- the oracle, batched
def subgoal_table(maze, gi):
    """teleport_env.oracle_action's BFS subgoal for every cell of the map (wall cells too), goal cell gi -> (Hm, Wm, 2)"""
    Hm, Wm = maze.shape
    d = np.full((Hm, Wm), np.inf)
    d[gi] = 0
    q = [gi]
    while q:
        i, j = q.pop(0)
        for di, dj in DIRS4:
            ni, nj = i + di, j + dj
            if 0 <= ni < Hm and 0 <= nj < Wm and maze[ni, nj] == 0 and d[ni, nj] == np.inf:
                d[ni, nj] = d[i, j] + 1
                q.append((ni, nj))
    tab = np.zeros((Hm, Wm, 2), np.int64)
    for i in range(Hm):
        for j in range(Wm):
            sub = (i, j)
            for di, dj in DIRS4:
                ni, nj = i + di, j + dj
                if 0 <= ni < Hm and 0 <= nj < Wm and maze[ni, nj] == 0 and d[ni, nj] < d[sub]:
                    sub = (ni, nj)
            tab[i, j] = sub
    return tab


class Oracle:
    """OGBench's oracle expert on a given map, batched: positions (n, 2) + goal-table index (n,) -> unit-vector actions
    (n, 2), as teleport_env.oracle_action. Decoded positions off the map are clamped onto its border cells."""

    def __init__(self, maze, goal_cells, device):
        self.tab = torch.from_numpy(np.stack([subgoal_table(maze, g) for g in goal_cells])).to(device)
        self.Hm, self.Wm = maze.shape

    def __call__(self, p, gidx):
        i = torch.floor((p[:, 1] + 4 + 2) / 4).long().clamp(0, self.Hm - 1)
        j = torch.floor((p[:, 0] + 4 + 2) / 4).long().clamp(0, self.Wm - 1)
        sub = self.tab[gidx, i, j]
        c = torch.stack([4.0 * sub[:, 1] - 4.0, 4.0 * sub[:, 0] - 4.0], -1).to(p.dtype)
        d = c - p
        return (d / (d.norm(dim=-1, keepdim=True) + 1e-6)).clamp(-1, 1)


def oracle_check(maps, goal_cells, gxy, n=2000):
    """the batched oracle vs teleport_env.oracle_action at random positions on the map (float64): max |difference|"""
    rng = np.random.default_rng(3)
    worst = 0.0
    for m in maps.values():
        o = Oracle(m, goal_cells, "cpu")
        Hm, Wm = m.shape
        P = np.stack([rng.uniform(-6, 4 * Wm - 6, n), rng.uniform(-6, 4 * Hm - 6, n)], 1)
        gi = rng.integers(0, len(goal_cells), n)
        goal = np.stack([te.ij_to_xy(goal_cells[k]) for k in gi])
        a = o(torch.from_numpy(P), torch.from_numpy(gi)).numpy()
        ref = np.stack([te.oracle_action(m, P[k], goal[k]) for k in range(n)])
        worst = max(worst, float(np.abs(a - ref).max()))
    return worst


# ----------------------------------------------------------------------------- ground truth
def real_stats(experts, jobs, sxy, gxy):
    """the experts' real episodes for the same (task, seed) starts: per route and task the decision of success (0 =
    none within the episode), trapped / teleport rates, first exits; plus the start / goal check"""
    real, err = {}, 0.0
    for route in ROUTES:
        by = {(e["task"], e["seed"]): e for e in experts[route]["episodes"]}
        eps = [by[j] for j in jobs]
        err = max(err, float(np.abs(np.array([e["start_xy"] for e in eps]) - sxy).max()),
                  float(np.abs(np.array([e["goal_xy"] for e in eps]) - gxy).max()))
        real[route] = {}
        for t in TASKS:
            et = [e for e in eps if e["task"] == t]
            ex = [0, 0, 0, 0]
            for e in et:
                if e["exits"]:
                    ex[e["exits"][0]] += 1
            real[route][str(t)] = {
                "dec": [math.ceil(e["success_step"] / te.REPEAT) if e["success"] else 0 for e in et],
                "trapped": float(np.mean([e["trapped"] for e in et])),
                "teleport": float(np.mean([e["teleports"] > 0 for e in et])), "first_exit": ex}
    return real, err


# ----------------------------------------------------------------------------- imagination
@torch.no_grad()
def encode_frames(wm, frames, bs=512):
    out = []
    for i in range(0, len(frames), bs):
        fr = torch.from_numpy(frames[i:i + bs]).to(DEV).permute(0, 3, 1, 2)
        with torch.autocast(**AMP):
            out.append(wm.encode(to_img(fr, DEV, size=112)).float())
    return torch.cat(out)


@torch.no_grad()
def lewm_sigma(wm, v_px, val, act_mu, act_sd):
    """per-dimension std of LeWM's one-step latent residuals on N_RES random VAL windows (4 rows of one episode)"""
    ep = val["episode_idx"]
    ok = np.flatnonzero(ep[:-H] == ep[H:])
    rows = np.sort(np.random.default_rng(8).choice(ok, N_RES, replace=False))
    z = pe.encode_rows(wm, v_px, (rows[:, None] + np.arange(H + 1)).reshape(-1)).float().view(len(rows), H + 1, -1)
    A = np.nan_to_num((val["action"][rows[:, None] + np.arange(H)] - act_mu) / act_sd).astype(np.float32)
    with torch.autocast(**AMP):
        pred = wm.step(z[:, :H], torch.from_numpy(A).to(DEV), None).float()
    resid = z[:, H] - pred
    return resid.std(0), {"sigma_mean": resid.std(0).mean().item(), "resid_norm_mean": resid.norm(dim=-1).mean().item(),
                          "latent_norm_mean": z[:, H].norm(dim=-1).mean().item(), "windows": len(rows)}


@torch.no_grad()
def imagine(wm, probe, z0, goal, gidx, oracle, a_mu, a_sd, n_s, sigma, seed):
    """z0 (S, D) start latents, goal (S, 2), gidx (S,) -> per rollout (S * n_s, start-major): decision of success (0 =
    not within T_MAX), final decoded position, number of decoded jumps (> 2 units in one decision), the first jump's
    landing position (NaN if none)"""
    S, D = z0.shape
    R = S * n_s
    g = torch.Generator(device=DEV).manual_seed(seed)
    zh = z0.repeat_interleave(n_s, 0)[:, None].repeat(1, H, 1).contiguous()
    a_zero = ((torch.zeros(1, 10, device=DEV) - a_mu) / a_sd)[0]
    ah = a_zero[None, None].repeat(R, H - 1, 1)
    G, gi = goal.repeat_interleave(n_s, 0), gidx.repeat_interleave(n_s, 0)
    p = probe(zh[:, -1])
    succ = torch.zeros(R, dtype=torch.long, device=DEV)
    jumps = torch.zeros(R, dtype=torch.long, device=DEV)
    land = torch.full((R, 2), float("nan"), device=DEV)
    alive = torch.arange(R, device=DEV)
    for t in range(T_MAX):
        if len(alive) == 0:
            break
        for c in range(0, len(alive), BATCH):
            idx = alive[c:c + BATCH]
            a = oracle(p[idx], gi[idx])
            act = torch.cat([ah[idx], ((a.repeat(1, 5) - a_mu) / a_sd)[:, None]], 1)
            noise = torch.randn(len(idx), H, D, device=DEV, generator=g)
            with torch.autocast(**AMP):
                zn = wm.step(zh[idx], act, noise).float()
            if sigma is not None:
                zn = zn + sigma * torch.randn(zn.shape, device=DEV, generator=g)
            pn = probe(zn)
            jump = (pn - p[idx]).norm(dim=-1) > 2.0
            new = jump & (jumps[idx] == 0)
            land[idx[new]] = pn[new]
            jumps[idx] += jump.long()
            zh[idx] = torch.cat([zh[idx, 1:], zn[:, None]], 1)
            ah[idx] = act[:, 1:]
            p[idx] = pn
            done = (pn - G[idx]).norm(dim=-1) <= GOAL_R
            succ[idx[done]] = t + 1
        alive = alive[succ[alive] == 0]
    return {"succ": succ.view(S, n_s).cpu().numpy(), "final": p.view(S, n_s, 2).cpu().numpy().astype(np.float64),
            "jumps": jumps.view(S, n_s).cpu().numpy(), "land": land.view(S, n_s, 2).cpu().numpy().astype(np.float64)}


def per_task(r, task_of):
    out = {}
    fi = np.floor((r["final"][..., 1] + 6) / 4).astype(int)
    fj = np.floor((r["final"][..., 0] + 6) / 4).astype(int)
    trapped = (fi == te.SEALED_IJ[0]) & (fj == te.SEALED_IJ[1]) & (r["succ"] == 0)
    dex = np.linalg.norm(r["land"][..., None, :] - te.EXIT_XY, axis=-1)  # (S, n_s, 3), NaN without a jump
    lab = np.where(np.nan_to_num(dex, nan=np.inf).min(-1) <= 2.0, np.nan_to_num(dex, nan=np.inf).argmin(-1), 3)
    for t in TASKS:
        m = task_of == t
        jm = r["jumps"][m] > 0
        out[str(t)] = {"succ": r["succ"][m].tolist(), "trapped": float(trapped[m].mean()),
                       "teleport": float(jm.mean()), "jumps_mean": float(r["jumps"][m].mean()),
                       "first_exit": [int(((lab[m] == e) & jm).sum()) for e in range(4)]}
    return out


# ----------------------------------------------------------------------------- scores, tables, figures
def pred_curves(succ):
    """(S, n) decisions of success -> per-start share successful by each budget (S, len(BUDGETS))"""
    s = np.asarray(succ)[..., None]
    return ((s > 0) & (s <= BUDGETS)).mean(1)


def true_curve(dec):
    d = np.asarray(dec)[:, None]
    return ((d > 0) & (d <= BUDGETS)).mean(0)


def decide(pn, pa, tn, ta):
    tie = np.isclose(pn, pa)
    pick_n = pn > pa
    got = np.where(tie, (tn + ta) / 2, np.where(pick_n, tn, ta))
    correct = np.where(tie, 0.5, (pick_n == (tn > ta)).astype(float))
    return np.maximum(tn, ta) - got, correct


def analyse(res, real):
    TR = {r: {t: true_curve(real[r][str(t)]["dec"]) for t in TASKS} for r in ROUTES}
    decisive = np.concatenate([np.abs(TR["expert_naive"][t] - TR["expert_avoid"][t]) > MARGIN for t in DECIDE_TASKS])
    rng = np.random.default_rng(12)
    first = next(iter(res.values()))["expert_naive"]
    boot = {t: rng.integers(0, len(first[str(t)]["succ"]), (N_BOOT, len(first[str(t)]["succ"]))) for t in DECIDE_TASKS}
    for t in TASKS:  # after the decision tasks, so their draws (and intervals) are unchanged
        boot.setdefault(t, rng.integers(0, len(first[str(t)]["succ"]), (N_BOOT, len(first[str(t)]["succ"]))))
    an = {"budgets": BUDGETS.tolist(), "decisive_pairs": int(decisive.sum()), "pairs": len(decisive), "models": {},
          "true": {r: {str(t): TR[r][t].tolist() for t in TASKS} for r in ROUTES}}
    for lab, d in res.items():
        PS = {r: {t: pred_curves(d[r][str(t)]["succ"]) for t in TASKS} for r in ROUTES}
        reg, cor, breg, bcor = [], [], [], []
        for t in DECIDE_TASKS:
            pn, pa = PS["expert_naive"][t], PS["expert_avoid"][t]
            tn, ta = TR["expert_naive"][t], TR["expert_avoid"][t]
            r_, c_ = decide(pn.mean(0), pa.mean(0), tn, ta)
            reg.append(r_)
            cor.append(c_)
            bi = boot[t]
            rb, cb = decide(pn[bi].mean(1), pa[bi].mean(1), tn[None], ta[None])
            breg.append(rb)
            bcor.append(cb)
        reg, cor = np.concatenate(reg), np.concatenate(cor)
        breg, bcor = np.concatenate(breg, 1), np.concatenate(bcor, 1)
        verr = np.mean([np.abs(PS[r][t].mean(0) - TR[r][t]).mean() for r in ROUTES for t in TASKS])
        bverr = np.mean([np.abs(PS[r][t][boot[t]].mean(1) - TR[r][t][None]).mean(1) for r in ROUTES for t in TASKS], 0)
        an["models"][lab] = {
            "regret": float(reg.mean()), "regret_ci": np.percentile(breg.mean(1), [2.5, 97.5]).tolist(),
            "accuracy": float(cor[decisive].mean()),
            "accuracy_ci": np.percentile(bcor[:, decisive].mean(1), [2.5, 97.5]).tolist(), "value_error": float(verr),
            "value_error_ci": np.percentile(bverr, [2.5, 97.5]).tolist(),
            "curves": {r: {str(t): PS[r][t].mean(0).tolist() for t in TASKS} for r in ROUTES}}
    for name, pick in (("always teleport route", "expert_naive"), ("always detour", "expert_avoid")):
        tn = np.concatenate([TR["expert_naive"][t] for t in DECIDE_TASKS])
        ta = np.concatenate([TR["expert_avoid"][t] for t in DECIDE_TASKS])
        got = tn if pick == "expert_naive" else ta
        ok = (tn > ta) if pick == "expert_naive" else (ta > tn)
        an[name] = {"regret": float((np.maximum(tn, ta) - got).mean()), "accuracy": float(ok[decisive].mean())}
    return an


def disc(x, g):
    """decisions of success (0 = none) -> discounted success gamma^T"""
    x = np.asarray(x, float)
    return np.where(x > 0, g ** x, 0.0)


def discounted(res, real):
    """POST HOC (chosen after the route-choice results, the user's go-ahead 2026-12-07): per task the model picks the
    route with the higher predicted expected discounted success E[gamma^T 1(goal reached by T_MAX)], T = decisions to
    the goal, as an RL return values a route; regret = best true value - true value of the pick, mean over tasks
    1, 3, 4, 5. gamma = GAMMA_MAIN (the actor-critic's discount, fixed in its design) and a sweep GAMMAS (gamma = 1:
    success by T_MAX, no time preference). 95% intervals: bootstrap over starts (real episodes fixed)."""
    rng = np.random.default_rng(13)
    first = next(iter(res.values()))["expert_naive"]
    boot = {t: rng.integers(0, len(first[str(t)]["succ"]), (N_BOOT, len(first[str(t)]["succ"]))) for t in DECIDE_TASKS}
    out = {"gammas": list(GAMMAS), "gamma_main": GAMMA_MAIN, "true": {}, "best": {}, "models": {}}
    for g in GAMMAS:
        T_ = {r: {str(t): float(disc(real[r][str(t)]["dec"], g).mean()) for t in DECIDE_TASKS} for r in ROUTES}
        out["true"][str(g)] = T_
        out["best"][str(g)] = ["teleport" if T_["expert_naive"][str(t)] > T_["expert_avoid"][str(t)] else "detour"
                               for t in DECIDE_TASKS]
    for lab, d in res.items():
        m = {}
        for g in GAMMAS:
            T_ = out["true"][str(g)]
            reg, breg, picks, pv = [], [], [], {}
            for t in DECIDE_TASKS:
                vn = disc(d["expert_naive"][str(t)]["succ"], g).mean(1)  # per start
                va = disc(d["expert_avoid"][str(t)]["succ"], g).mean(1)
                tn, ta = T_["expert_naive"][str(t)], T_["expert_avoid"][str(t)]
                r_, _ = decide(vn.mean(), va.mean(), tn, ta)
                rb, _ = decide(vn[boot[t]].mean(1), va[boot[t]].mean(1), tn, ta)
                reg.append(float(r_))
                breg.append(rb)
                picks.append("tie" if np.isclose(vn.mean(), va.mean()) else "teleport" if vn.mean() > va.mean()
                             else "detour")
                pv[str(t)] = {"expert_naive": float(vn.mean()), "expert_avoid": float(va.mean())}
            m[str(g)] = {"regret": float(np.mean(reg)),
                         "regret_ci": np.percentile(np.mean(breg, 0), [2.5, 97.5]).tolist(),
                         "regret_per_task": reg, "picks": picks, "pred": pv}
        out["models"][lab] = m
    for name, pick in (("always teleport route", "expert_naive"), ("always detour", "expert_avoid")):
        out[name] = {str(g): float(np.mean([max(out["true"][str(g)]["expert_naive"][str(t)],
                                                out["true"][str(g)]["expert_avoid"][str(t)])
                                            - out["true"][str(g)][pick][str(t)] for t in DECIDE_TASKS]))
                     for g in GAMMAS}
    return out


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


def report(res, real, fig_dir, tab_dir):
    an = analyse(res, real)
    labs = list(res)
    last = len(BUDGETS) - 1
    # tables
    rows = []
    for lab in labs:
        m = an["models"][lab]
        row = {"model": lab, "decision accuracy": m["accuracy"], "acc lo": m["accuracy_ci"][0],
               "acc hi": m["accuracy_ci"][1], "mean regret": m["regret"], "regret lo": m["regret_ci"][0],
               "regret hi": m["regret_ci"][1], "value error": m["value_error"], "verr lo": m["value_error_ci"][0],
               "verr hi": m["value_error_ci"][1]}
        for r, rn in ROUTES.items():
            row[f"{rn} success (pred)"] = float(np.mean([m["curves"][r][str(t)][last] for t in DECIDE_TASKS]))
            row[f"{rn} success (true)"] = float(np.mean([an["true"][r][str(t)][last] for t in DECIDE_TASKS]))
        row["teleport route trapped (pred)"] = float(np.mean([res[lab]["expert_naive"][str(t)]["trapped"]
                                                              for t in DECIDE_TASKS]))
        row["teleport route trapped (true)"] = float(np.mean([real["expert_naive"][str(t)]["trapped"]
                                                              for t in DECIDE_TASKS]))
        rows.append(row)
    for name in ("always teleport route", "always detour"):
        rows.append({"model": name, "decision accuracy": an[name]["accuracy"], "mean regret": an[name]["regret"]})
    ac.write_table(rows, tab_dir / "route_choice",
                   f"Route choice in imagination (fmjepa/teleport_route.py). Tasks {DECIDE_TASKS}, budgets "
                   f"{BUDGETS[0]}-{BUDGETS[-1]} decisions (step {BUDGETS[1] - BUDGETS[0]}): each model picks the route "
                   "(OGBench oracle taking teleporters vs avoiding them) its own imagination predicts more successful "
                   "within the budget. Regret = best true success - true success of the pick (mean over all "
                   f"{an['pairs']} task x budget pairs); accuracy over the {an['decisive_pairs']} pairs whose true "
                   f"successes differ by > {MARGIN}; ties count half; 95% bootstrap intervals over starts. Value error = "
                   "mean |predicted - true success| (5 tasks, both routes, all budgets). Success / trapped at "
                   f"{BUDGETS[-1]} decisions, mean over tasks {DECIDE_TASKS}. Truth: {N_START} real episodes per task.")
    trow = []
    for lab in labs:
        for t in TASKS:
            for r, rn in ROUTES.items():
                d, tr = res[lab][r][str(t)], real[r][str(t)]
                s = np.asarray(d["succ"])
                ok_t = [x for x in tr["dec"] if x > 0]
                n_j = max(1, sum(d["first_exit"]))
                trow.append({"model": lab, "task": t, "route": rn,
                             "success (pred)": an["models"][lab]["curves"][r][str(t)][last],
                             "success (true)": an["true"][r][str(t)][last],
                             "decisions to goal (pred)": float(s[s > 0].mean()) if (s > 0).any() else None,
                             "decisions to goal (true)": float(np.mean(ok_t)) if ok_t else None,
                             "trapped (pred)": d["trapped"], "trapped (true)": tr["trapped"],
                             "teleport (pred)": d["teleport"], "teleport (true)": tr["teleport"],
                             "first jump (1,7)/(6,1)/(6,10)/none (pred)":
                                 "/".join(f"{x / n_j:.2f}" for x in d["first_exit"]),
                             "first exit (1,7)/(6,1)/(6,10) (true)":
                                 "/".join(f"{x / max(1, sum(tr['first_exit'])):.2f}" for x in tr["first_exit"][:3])})
    ac.write_table(trow, tab_dir / "route_tasks",
                   f"Per task and route: predicted (imagined, {N_S} rollouts per start for the stochastic models) vs "
                   f"true (real episodes) success within {BUDGETS[-1]} decisions, mean decisions to the goal among "
                   "successes, trapped in the sealed (1,7) room, any teleport, and where the first jump lands.")
    crow = [{"model": lab, "task": t, "route": rn, "budget": int(b), "pred": an["models"][lab]["curves"][r][str(t)][k],
             "true": an["true"][r][str(t)][k]}
            for lab in labs for t in TASKS for r, rn in ROUTES.items() for k, b in enumerate(BUDGETS)]
    ac.write_table(crow, tab_dir / "route_curves", "Success within each budget, predicted vs true (long format).")
    # figure 1: success-by-budget curves
    plt, INK, MUTED = style()
    fig, ax = plt.subplots(2, len(TASKS), figsize=(2.2 * len(TASKS), 4.4), sharey=True, squeeze=False)
    for ri, (r, rn) in enumerate(ROUTES.items()):
        for ti, t in enumerate(TASKS):
            a = ax[ri, ti]
            a.plot(BUDGETS, an["true"][r][str(t)], color=INK, lw=2.2, label="true (real episodes)")
            for lab in labs:
                a.plot(BUDGETS, an["models"][lab]["curves"][r][str(t)], color=COL[lab], ls=LS[lab], label=lab)
            a.set_ylim(-0.03, 1.03)
            a.set_title(f"task {t}: {rn}" + (" (control)" if t not in DECIDE_TASKS else ""))
            if ri == 1:
                a.set_xlabel("budget (decisions)")
            if ti == 0:
                a.set_ylabel("success within budget")
    h, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"route_curves.{ext}")
    plt.close(fig)
    # figure 2: prediction error, predicted trap risk of the teleport route, choice accuracy, regret (pre-registered)
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 4, figsize=(13.0, 3.1))
    x = np.arange(len(labs))
    bars = (("value_error", "prediction error\n(mean |predicted - true success|)"),
            (None, "teleport route: share of runs\nending trapped in the sealed room"),
            ("accuracy", f"correct route choices\n(task x budget pairs whose routes differ by > {MARGIN})"),
            ("regret", "regret: true success lost by the choice\n(all task x budget pairs)"))
    for a, (key, title) in zip(ax, bars):
        if key is None:
            y = np.array([np.mean([res[lab]["expert_naive"][str(t)]["trapped"] for t in DECIDE_TASKS]) for lab in labs])
            a.bar(x, y, color=[COL[lab] for lab in labs], width=0.7)
            a.axhline(np.mean([real["expert_naive"][str(t)]["trapped"] for t in DECIDE_TASKS]), color=INK, lw=1.6)
            a.set_ylim(0, 1.0)
        else:
            y = np.array([an["models"][lab][key] for lab in labs])
            ci = np.array([an["models"][lab][f"{key}_ci"] for lab in labs])
            a.bar(x, y, color=[COL[lab] for lab in labs], width=0.7)
            a.errorbar(x, y, yerr=np.clip([y - ci[:, 0], ci[:, 1] - y], 0, None), fmt="none", ecolor=INK, capsize=2,
                       lw=0.8)
            if key != "value_error":
                a.axhline(an["always detour"][key], color=MUTED, ls="--", lw=0.9)
                a.axhline(an["always teleport route"][key], color=MUTED, ls=":", lw=0.9)
        a.set_title(title)
        a.set_xticks(x, labs, rotation=35, ha="right")
    ax[2].set_ylim(0, 1.05)
    fig.legend([Line2D([], [], color=INK, lw=1.6), Line2D([], [], color=MUTED, ls="--", lw=0.9),
                Line2D([], [], color=MUTED, ls=":", lw=0.9)],
               ["true (real episodes)", "always detour", "always teleport route"],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"route_choice.{ext}")
    plt.close(fig)
    # post hoc: route choice by expected discounted success (discounted())
    dd = discounted(res, real)
    gm = str(GAMMA_MAIN)
    drow = []
    for g in GAMMAS:
        drow.append({"model": "true best route", "gamma": g, "picks t1/t3/t4/t5": "/".join(dd["best"][str(g)])})
        for lab in labs:
            m = dd["models"][lab][str(g)]
            drow.append({"model": lab, "gamma": g, "mean regret": m["regret"], "regret lo": m["regret_ci"][0],
                         "regret hi": m["regret_ci"][1], "picks t1/t3/t4/t5": "/".join(m["picks"]),
                         "regret t1/t3/t4/t5": "/".join(f"{v:.3f}" for v in m["regret_per_task"])})
        for name in ("always teleport route", "always detour"):
            drow.append({"model": name, "gamma": g, "mean regret": dd[name][str(g)]})
    ac.write_table(drow, tab_dir / "route_discounted",
                   "POST HOC (score chosen after the pre-registered route-choice results in route_choice): per task "
                   f"{DECIDE_TASKS} each model picks the route with the higher predicted expected discounted success "
                   f"E[gamma^T 1(goal by {T_MAX} decisions)], T = decisions to the goal; regret = best true value - true "
                   f"value of the pick, mean over the 4 tasks. gamma = {GAMMA_MAIN} is the actor-critic's discount; "
                   "gamma = 1 = success by the limit. 95% bootstrap intervals over starts; truth = the real episodes.")
    vrow = []
    for t in DECIDE_TASKS:
        for lab in ["true"] + labs:
            if lab == "true":
                vn, va = (dd["true"][gm][r][str(t)] for r in ROUTES)
            else:
                vn, va = (dd["models"][lab][gm]["pred"][str(t)][r] for r in ROUTES)
            vrow.append({"task": t, "model": lab, "teleport route value": vn, "detour value": va,
                         "teleport - detour": vn - va})
    ac.write_table(vrow, tab_dir / "route_discounted_values",
                   f"POST HOC: expected discounted success (gamma = {GAMMA_MAIN}) of each route, predicted vs true.")
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
    gx = np.arange(len(GAMMAS))
    a = ax[0]
    for lab in labs:
        y = np.array([dd["models"][lab][str(g)]["regret"] for g in GAMMAS])
        ci = np.array([dd["models"][lab][str(g)]["regret_ci"] for g in GAMMAS])
        a.plot(gx, y, color=COL[lab], ls=LS[lab], marker="o", ms=3, label=lab)
        a.fill_between(gx, ci[:, 0], ci[:, 1], color=COL[lab], alpha=0.12, lw=0)
    a.plot(gx, [dd["always detour"][str(g)] for g in GAMMAS], color=MUTED, ls="--", lw=0.9, label="always detour")
    a.plot(gx, [dd["always teleport route"][str(g)] for g in GAMMAS], color=MUTED, ls=":", lw=0.9,
           label="always teleport route")
    a.axvline(GAMMAS.index(GAMMA_MAIN), color=INK, lw=0.6, alpha=0.5)
    a.set_xticks(gx, [str(g) for g in GAMMAS])
    a.set_xlabel("discount per decision (gamma)")
    a.set_ylabel("regret (discounted success lost)")
    a.set_title("choosing by expected discounted success")
    a = ax[1]
    w = 0.8 / (len(labs) + 1)
    tx = np.arange(len(DECIDE_TASKS))
    for k, lab in enumerate(["true"] + labs):
        y = [next(r["teleport - detour"] for r in vrow if r["task"] == t and r["model"] == lab) for t in DECIDE_TASKS]
        a.bar(tx + (k - len(labs) / 2) * w, y, width=w, color=INK if lab == "true" else COL[lab],
              label="true (real episodes)" if lab == "true" else None)
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_xticks(tx, [f"task {t}" for t in DECIDE_TASKS])
    a.set_ylabel(f"value of teleport route - detour\n(gamma = {GAMMA_MAIN}; > 0: prefer the shortcut)")
    a.set_title(f"predicted vs true advantage of the shortcut (gamma = {GAMMA_MAIN})")
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    fig.legend(h1 + h0, l1 + l0, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("post-hoc analysis (score chosen after the route-choice results)", fontsize=8, color=MUTED)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"route_discounted.{ext}")
    plt.close(fig)
    print((tab_dir / "route_discounted.md").read_text(), flush=True)
    print((tab_dir / "route_choice.md").read_text(), flush=True)
    return an


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    tab_dir = out / "tables" if SMOKE else REPO / "v2/paper_data/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    if "--figs-only" in sys.argv:
        d = json.loads((out / "route.json").read_text())
        report(d["imagined"], d["real"], fig_dir, tab_dir)
        return
    t0 = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True  # the probe's distances stay in full float32 (FastProbe)
    torch.backends.cudnn.allow_tf32 = True
    experts = json.loads(EXPERTS.read_text())
    jobs = [(t, s) for t in TASKS for s in ac.seeds(t, N_START, ac.SEED_FINAL)]
    frames, sxy, gxy, maze = te.render_starts(jobs)
    real, start_err = real_stats(experts, jobs, sxy, gxy)
    maps = {"expert_naive": np.asarray(maze).copy(), "expert_avoid": np.asarray(maze).copy()}
    for ij in te.TELE_IN_IJ:
        maps["expert_avoid"][ij] = 1
    goal_cells = sorted({te.xy_to_ij(g) for g in gxy})
    o_err = oracle_check(maps, goal_cells, gxy)
    print(f"{len(jobs)} starts rendered; start / goal vs the experts' episodes: max |diff| {start_err:.2e}; batched "
          f"oracle vs oracle_action: max |diff| {o_err:.2e}; goal cells {goal_cells} | {time.time() - t0:.0f}s",
          flush=True)
    if start_err > 1e-6 or o_err > 1e-6:
        raise SystemExit("CHECK FAILED: starts or oracle differ from the real episodes")
    gidx = torch.tensor([goal_cells.index(te.xy_to_ij(g)) for g in gxy], device=DEV)
    oracles = {r: Oracle(m, goal_cells, DEV) for r, m in maps.items()}
    task_of = np.array([t for t, _ in jobs])
    G = torch.from_numpy(gxy).float().to(DEV)
    S0 = torch.from_numpy(sxy).float().to(DEV)

    data = LeWMTeleport(H, workers=0)
    vf = h5py.File(ac.val_file(data), "r")
    val = {k: vf[k][:] for k in ("action", "episode_idx")}
    v_px, tr_px = vf["pixels"], data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as ksel / drift
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    a_mu, a_sd = data.act_mean.to(DEV), data.act_std.to(DEV)
    act_mu, act_sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    res, meta_m = {}, {}
    for mi, (arm, spec, Ks) in enumerate(MODELS):
        t1 = time.time()
        wm = ac.load_wm(spec, data)
        krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
        probe = ac.FastProbe(krr)
        z0 = encode_frames(wm, frames)
        perr = (probe(z0) - S0).norm(dim=-1)
        meta_m[arm] = {"probe_c": krr.c, "probe_alpha": krr.a, "start_decode_err_mean": perr.mean().item(),
                       "start_decode_err_max": perr.max().item()}
        if arm == "LeWM":
            sigma, info = lewm_sigma(wm, v_px, val, act_mu, act_sd)
            meta_m[NOISY] = info
            variants = [("LeWM", None, 1, None), (NOISY, None, N_S, sigma)]
        else:
            variants = [(f"{arm} K={K}", K, N_S, None) for K in Ks]
        print(f"[{arm}] ready in {time.time() - t1:.0f}s: probe c {krr.c} alpha {krr.a}, start decode error mean "
              f"{perr.mean().item():.3f} max {perr.max().item():.3f}" +
              (f" | LeWM residual sigma mean {meta_m[NOISY]['sigma_mean']:.4f} (residual norm "
               f"{meta_m[NOISY]['resid_norm_mean']:.3f}, latent norm {meta_m[NOISY]['latent_norm_mean']:.3f})"
               if arm == "LeWM" else ""), flush=True)
        for vi, (lab, K, n_s, sig) in enumerate(variants):
            if K is not None:
                wm.m.K_pred = K
            res[lab] = {}
            for ri, r in enumerate(ROUTES):
                t2 = time.time()
                out_r = imagine(wm, probe, z0, G, gidx, oracles[r], a_mu, a_sd, n_s, sig, seed=100 * mi + 10 * vi + ri)
                res[lab][r] = per_task(out_r, task_of)
                d, tr = res[lab][r], real[r]
                print(f"[{lab}] {ROUTES[r]}: success by {T_MAX} "
                      f"{[round(float((np.asarray(d[str(t)]['succ']) > 0).mean()), 2) for t in TASKS]} (true "
                      f"{[round(float((np.asarray(tr[str(t)]['dec']) > 0).mean()), 2) for t in TASKS]}) | trapped "
                      f"{np.mean([d[str(t)]['trapped'] for t in DECIDE_TASKS]):.2f} (true "
                      f"{np.mean([tr[str(t)]['trapped'] for t in DECIDE_TASKS]):.2f}) | teleport "
                      f"{np.mean([d[str(t)]['teleport'] for t in TASKS]):.2f} (true "
                      f"{np.mean([tr[str(t)]['teleport'] for t in TASKS]):.2f}) | {time.time() - t2:.0f}s", flush=True)
        del wm, probe
        torch.cuda.empty_cache()
    meta = {"models": {a: s for a, s, _ in MODELS}, "N_START": N_START, "N_S": N_S, "T_MAX": T_MAX,
            "budgets": BUDGETS.tolist(), "MARGIN": MARGIN, "N_RES": N_RES, "N_BOOT": N_BOOT, "GOAL_R": GOAL_R,
            "start_check_max_abs": start_err, "oracle_check_max_abs": o_err, "goal_cells": goal_cells,
            "per_model": meta_m, "experts": str(EXPERTS.relative_to(REPO))}
    (out / "route.json").write_text(json.dumps({"meta": meta, "imagined": res, "real": real}))
    report(res, real, fig_dir, tab_dir)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out / 'route.json'} | {tab_dir} | {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
