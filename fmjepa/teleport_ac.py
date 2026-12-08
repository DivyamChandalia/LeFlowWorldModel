"""Teleport actor-critic in imagination: does the world model teach a policy the teleporter's risk?
(the user, 2026-12-07: "Go forward with teleport actor critic also choose optimal k" + "Compare it to lewm")

Task: OGBench pointmaze-teleport, its 5 evaluation tasks, at the decision rate of the training data (one 2-d action held
for 5 env steps; 200 decisions = OGBench's 1000-step limit; success = within 1 unit of the goal). A teleporter sends the
agent to one of 3 exits uniformly; exit (1,7) is a sealed one-cell room, so a jump ends the episode in failure with
probability 1/3. Whether a teleporter is worth entering depends on that risk, which the policy can only learn from a
world model that predicts the exits (not their average).

World models (frozen; decision-rate data, epoch 10): LeWM TA5_lewm_lam0.13 (deterministic), seq-flow TA5_seqflow_lam0.16
and DF seq-flow TA5_dfseqflow_lam0.16 (K Euler steps per prediction, chosen in step 1). One seed each.

1. K (mode ksel; the rule is fixed here, before any result): K in {1, 2, 4, 8, 16, 32} for each flow arm, scored on VAL
   with the RBF position probe of probe_eval_teleport.py:
     (a) one-step branching on the VAL jump windows (true actions, M = 16 samples): mean energy score / mean copy distance
     (b) 15-step open-loop rollouts (true actions, 512 VAL windows, 8 samples): energy score of the decoded position at
         step 15 (maze units)
   K* = the smallest K within 2% of the best K on both (a) and (b) (if no K is, the K with the smallest sum of the two
   ratios to the best). Also reported: valid fraction, windows with >= 2
   exits, exit-share TV, rollout ES at steps 1/5/10, ms per imagined step (batch 1024; timed while other jobs share the
   GPU, so indicative only). LeWM gets (a) and (b) once, as reference.
2. Actor-critic (mode train), identical for the three world models (DreamerV3-style: REINFORCE with a learned baseline,
   no gradient through the world model):
   * features [z_t, z_t - z_{t-1}, probe(z_t), goal, goal - probe(z_t)] (positions in maze units, standardised), z = the
     world model's latent; probe = the arm's own RBF position probe (fit on 8,000 TRAIN frames as in
     probe_eval_teleport.py), so reaching the goal is judged from the latent, the same way for every arm.
   * imagination: B starts = random 3-row windows of the TRAIN file without a jump (latents of the frozen encoder, the
     data's actions at rows r, r+1); goal = the position 1-150 decisions later in the same episode (p = 0.5) or a random
     TRAIN position outside the sealed room (starts already within 1 unit of their goal are dropped); T = 15 decisions,
     the world model fed 3 latents + 3 actions as trained; reward 1 when probe(z_{t+1}) is within 1 unit of the goal,
     which ends the imagined episode.
   * lambda-returns (gamma 0.995, lambda 0.95) from an EMA target critic (rate 0.02); critic: weighted MSE; actor:
     -advantage x log-prob / max(1, EMA of the 5-95% return range) - 3e-4 x entropy; Gaussian actions (tanh mean, std
     0.1-1), clipped to [-1, 1] when executed; Adam 1e-4 (actor) / 3e-4 (critic); 15,000 updates (30,000 at first;
     halved by the user, 2026-12-07, after job chopper's imagined returns levelled off by ~6,000).
   * real-environment evaluation (fmjepa/teleport_env.py) at 1/4, 1/2, 3/4 and the end of training: frames rendered like
     the training data, encoded, the actor's mean action; 40 episodes per task (the last: 100 per task; episode seeds
     shared by all arms and the references): success, teleport entries, trapped episodes, exits landed on. Plus the
     same policy run inside its own world model from the same start frames for 200 decisions (imagined success, jumps,
     where the jumps land): the gap to the real numbers shows what the model got wrong.
3. References (mode experts): OGBench's oracle expert, teleport-naive and teleport-avoiding (teleport_env.py), 100
   episodes per task with the final-evaluation seeds.
4. Tables and figures (mode table) -> v2/paper_data/teleport/ac_*, paper/figs/v2/teleport/ac_*.
usage (through fmjepa/teleport_ac_run.py, which keeps the spawned env workers free of torch):
  teleport_ac_run.py ksel OUT | train SPEC OUT | experts OUT | table OUT
env: FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train LOCAL_DATASET_DIR (staged h5) FMJEPA_CKPT STABLEWM_HOME;
  SMOKE=1: tiny sizes and outputs under OUT only (the job's first check); AC_UPD AC_B AC_WORKERS AC_SLOTS override.
"""
import csv
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch._dynamo  # noqa: F401  (torch.compile settings, Trainer._compile)
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
import probe_eval_teleport as pe  # noqa: E402  (KRR, LeWMOwn, Ours, encode_rows, branching, jump_windows)
from teleport_data import LeWMTeleport  # noqa: E402
from teleport_env import EXIT_XY, SEALED_IJ, VecEnv  # noqa: E402
from train import to_img  # noqa: E402

DEV = "cuda"
AMP = dict(device_type="cuda", dtype=torch.bfloat16)
COMPILE = os.environ.get("AC_COMPILE", "1") == "1"  # torch.compile in the actor-critic runs (Trainer._compile)
# AC_K: the flow arms use this K instead of ksel.json's and write to AC_<run>_K<k> (the user, 2026-12-07: "test higher k")
K_OVERRIDE = int(os.environ["AC_K"]) if os.environ.get("AC_K") else None
FINAL_EVAL = os.environ.get("AC_FINAL_EVAL", "1") == "1"  # 0: no real-maze check at the last update (separate job)
# 0: no real-maze checks during training either (all checks in a CPU job from the saved checkpoints; the GPU never idles)
MID_EVAL = os.environ.get("AC_MID_EVAL", "1") == "1"
CKPT_EVERY = int(os.environ.get("AC_CKPT_EVERY", 0))  # also save the actor / critic every this many updates
SMOKE = os.environ.get("SMOKE", "0") == "1"
H = 3
SPECS = {"LeWM": "lewm:TA5_lewm_lam0.13", "seq-flow": "TA5_seqflow_lam0.16", "DF seq-flow": "TA5_dfseqflow_lam0.16"}
ARMS = tuple(SPECS)
KS = (1, 2) if SMOKE else (1, 2, 4, 8, 16, 32)
K_TOL = 0.02
T_ROLL, N_ROLL, M_ROLL = 15, (32 if SMOKE else 512), 8
N_FIT = 2000 if SMOKE else 8000
B = int(os.environ.get("AC_B", 64 if SMOKE else 1024))
T = 15
N_UPD = int(os.environ.get("AC_UPD", 40 if SMOKE else 15000))
EVAL_AT = sorted({N_UPD // 4, N_UPD // 2, 3 * N_UPD // 4, N_UPD})
LOG_EVERY = 10 if SMOKE else 250
GAMMA, LAM, ETA, TAU = 0.995, 0.95, 3e-4, 0.02
LR_A, LR_C = 1e-4, 3e-4
MIN_STD, MAX_STD = 0.1, 1.0
GOAL_R, P_FUTURE, FUT_MAX = 1.0, 0.5, 150
N_EP_MID, N_EP_FINAL = (1, 2) if SMOKE else (40, 100)
IMAG_STARTS, IMAG_LEN = (2, 10) if SMOKE else (32, 200)
WORKERS = int(os.environ.get("AC_WORKERS", 2 if SMOKE else 8))
SLOTS = int(os.environ.get("AC_SLOTS", 2 if SMOKE else 8))
ENC_ROWS = 30000 if SMOKE else None
TASKS = (1, 2, 3, 4, 5)
SEED_FINAL, SEED_MID = 100000, 200000
TRAP_XY = EXIT_XY[0]


def seeds(task, n, base):
    return [base + 1000 * task + i for i in range(n)]


def arm_of(spec):
    return "LeWM" if spec.startswith("lewm:") else "DF seq-flow" if "dfseqflow" in spec else "seq-flow"


def run_name(spec, k=None):
    return "AC_" + spec.replace("lewm:", "") + (f"_K{k}" if k is not None else "")


def load_wm(spec, data, K=None):
    if spec.startswith("lewm:"):
        return pe.LeWMOwn(spec.split(":", 1)[1])
    wm = pe.Ours(spec, data)
    if K is not None:
        wm.m.K_pred = int(K)
    return wm


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def val_file(data):
    tname = Path(data.ds.h5_path).name
    assert "_ar5_" in tname and pe.AR5, f"decision-rate data expected (FMJEPA_FS=1, FMJEPA_TELEPORT_DATA): {tname}"
    return Path(data.ds.h5_path).with_name(tname.replace("_train", "_val"))


class FastProbe:
    """The KRR probe's prediction with the kernel in float32 (cdist) and the weights in float64: exact enough
    (~1e-3 units) and fast for the imagination batches."""

    def __init__(self, krr):
        self.k = krr
        self.Xs = krr.Xs.float()
        self.mu, self.sd = krr.mu.float(), krr.sd.float()
        self.scale = float(krr.c * float(krr.med))

    def __call__(self, X):
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # cdist's matmul path: the RBF distances need full float32
        try:
            Xs = (X.float() - self.mu) / self.sd
            out = []
            for i in range(0, len(Xs), 4096):
                K = torch.exp(-torch.cdist(Xs[i:i + 4096], self.Xs).pow(2) / self.scale)
                out.append(((K.double() @ self.k.W) * self.k.ysd + self.k.ymu).float())
            return torch.cat(out)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32


# ----------------------------------------------------------------------------- 1. K selection
@torch.no_grad()
def rollout_es(wm, probe, v_px, val, rows, act_mu, act_sd, n_s, seed=11):
    """open-loop rollouts with the true actions: ES of the decoded position at steps 1..T_ROLL (maze units)"""
    W = len(rows)
    z0 = pe.encode_rows(wm, v_px, (rows[:, None] + np.arange(H)).reshape(-1)).float().view(W, H, -1)
    acts = (val["action"][rows[:, None] + np.arange(T_ROLL + H - 1)] - act_mu) / act_sd  # rows r .. r+T+1
    truth = val["state"][rows[:, None] + H + np.arange(T_ROLL), :2].astype(np.float64)  # rows r+3 .. r+T+2
    last = val["state"][rows + H - 1, :2].astype(np.float64)
    zh = z0.repeat_interleave(n_s, 0)
    A = torch.from_numpy(acts.astype(np.float32)).to(DEV).repeat_interleave(n_s, 0)
    g = torch.Generator(device=DEV).manual_seed(seed)
    P = []
    for h in range(T_ROLL):
        noise = torch.randn(len(zh), H, zh.shape[-1], device=DEV, generator=g)
        with torch.autocast(**AMP):
            zn = wm.step(zh, A[:, h:h + H], noise).float()
        P.append(probe.predict(zn.double()).cpu().numpy())
        zh = torch.cat([zh[:, 1:], zn[:, None]], 1)
    P = np.stack(P, 1).reshape(W, n_s, T_ROLL, 2)
    t1 = np.linalg.norm(P - truth[:, None], axis=-1).mean(1)  # (W, T)
    if n_s > 1:
        t2 = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1).sum((1, 2)) / (n_s * (n_s - 1))
    else:
        t2 = 0.0
    es = (t1 - 0.5 * t2).mean(0)
    copy = np.linalg.norm(last[:, None] - truth, axis=-1).mean(0)
    return {"es": es.tolist(), "copy": copy.tolist(), "samples": n_s, "windows": W}


@torch.no_grad()
def time_step(wm, D, n=1024, reps=10):
    zh, act = torch.randn(n, H, D, device=DEV), torch.randn(n, H, 10, device=DEV)
    noise = torch.randn(n, H, D, device=DEV)
    for _ in range(3):
        with torch.autocast(**AMP):
            wm.step(zh, act, noise)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        with torch.autocast(**AMP):
            wm.step(zh, act, noise)
    torch.cuda.synchronize()
    return 1000 * (time.time() - t0) / reps


def ksel(out):
    data = LeWMTeleport(H, workers=0)
    vf = h5py.File(val_file(data), "r")
    val = {k: vf[k][:] for k in ("state", "action", "teleport", "episode_idx")}
    v_px, tr_px = vf["pixels"], data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, N_FIT, replace=False))
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    wins = pe.jump_windows(val)
    if SMOKE:
        wins = wins[:64]
    ep = val["episode_idx"]
    L = T_ROLL + H - 1
    cand = np.flatnonzero(ep[:-L] == ep[L:])
    rows = np.sort(np.random.default_rng(3).choice(cand, N_ROLL, replace=False))
    act_mu, act_sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    print(f"K selection: {len(wins)} VAL jump windows, {len(rows)} rollout windows x {T_ROLL} steps, K in {KS}",
          flush=True)
    res = {"rule": f"smallest K within {K_TOL:.0%} of the best K on both the jump-window ES / mean copy and the "
                   f"rollout ES at step {T_ROLL}", "Ks": list(KS), "arms": {}, "chosen": {}}
    for arm, spec in SPECS.items():
        wm = load_wm(spec, data)
        probe = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
        D = probe.Xs.shape[1]
        rows_arm = {}
        for K in ([None] if arm == "LeWM" else KS):
            t0 = time.time()
            if K is not None:
                wm.m.K_pred = K
            b = pe.branching(wm, probe, v_px, val, wins, act_mu, act_sd, "unmasked")
            ro = rollout_es(wm, probe, v_px, val, rows, act_mu, act_sd, 1 if arm == "LeWM" else M_ROLL)
            r = {"K": K, "jump": b, "rollout": ro, "ms_per_step_b1024": time_step(wm, D)}
            rows_arm["-" if K is None else str(K)] = r
            print(f"{arm:12s} K {str(K):>4s} | jump ES/meancopy {b['es_over_mean_copy']:.3f} valid {b['valid']:.2f} "
                  f"2+ {b['windows_2plus_exits']:.2f} TV {b['exit_share_tv']} | rollout ES h1 {ro['es'][0]:.2f} "
                  f"h5 {ro['es'][4 if T_ROLL > 4 else -1]:.2f} h15 {ro['es'][-1]:.2f} (copy h15 {ro['copy'][-1]:.2f}) | "
                  f"{r['ms_per_step_b1024']:.1f} ms/step | {time.time() - t0:.0f}s", flush=True)
        res["arms"][arm] = rows_arm
        if arm != "LeWM":
            j = {k: v["jump"]["es_over_mean_copy"] for k, v in rows_arm.items()}
            ro15 = {k: v["rollout"]["es"][-1] for k, v in rows_arm.items()}
            ok = [int(k) for k in rows_arm if j[k] <= (1 + K_TOL) * min(j.values())
                  and ro15[k] <= (1 + K_TOL) * min(ro15.values())]
            res["chosen"][arm] = min(ok) if ok else int(min(rows_arm, key=lambda k: j[k] / min(j.values())
                                                                       + ro15[k] / min(ro15.values())))
            print(f"{arm}: chosen K = {res['chosen'][arm]}", flush=True)
        del wm
        torch.cuda.empty_cache()
    (out / "ksel.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- 2. actor-critic
class Net(nn.Module):
    def __init__(self, i, o, w=512, depth=3):
        super().__init__()
        layers, d = [], i
        for _ in range(depth):
            layers += [nn.Linear(d, w), nn.LayerNorm(w), nn.SiLU()]
            d = w
        layers.append(nn.Linear(d, o))
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)


class Actor(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.net = Net(i, 4)

    def dist(self, f):
        o = self.net(f)
        std = MIN_STD + (MAX_STD - MIN_STD) * torch.sigmoid(o[..., 2:] + 2.0)
        return torch.distributions.Normal(torch.tanh(o[..., :2]), std)

    def mode(self, f):
        return torch.tanh(self.net(f)[..., :2])


@torch.no_grad()
def encode_all(wm, px, n_rows, bs=4096):
    ex = ThreadPoolExecutor(1)
    fut = ex.submit(px.__getitem__, slice(0, min(bs, n_rows)))
    out = None
    for i in range(0, n_rows, bs):
        arr = fut.result()
        if i + bs < n_rows:
            fut = ex.submit(px.__getitem__, slice(i + bs, min(i + 2 * bs, n_rows)))
        fr = torch.from_numpy(arr).to(DEV).permute(0, 3, 1, 2)
        with torch.autocast(**AMP):
            z = wm.encode(to_img(fr, DEV, size=112)).float()
        if out is None:
            out = torch.empty(n_rows, z.shape[-1], device=DEV)
        out[i:i + len(z)] = z
    ex.shutdown()
    return out


class Trainer:
    def __init__(self, spec, out):
        self.spec, self.arm = spec, arm_of(spec)
        # speed: the world model runs in bf16 autocast; TF32 for the remaining float32 matmuls / convolutions (actor,
        # critic); the position probe keeps exact float32 (FastProbe); torch.compile below (Trainer._compile)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        kov = K_OVERRIDE if self.arm != "LeWM" else None
        self.dir = out / run_name(spec, kov)
        self.dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        self.vec = VecEnv(WORKERS, SLOTS)  # spawned before CUDA work; workers import numpy / mujoco only
        data = LeWMTeleport(H, workers=0)
        self.K = None
        if self.arm != "LeWM":
            self.K = kov if kov is not None else json.loads((out / "ksel.json").read_text())["chosen"][self.arm]
        self.wm = load_wm(spec, data, self.K)
        with h5py.File(data.ds.h5_path, "r") as f:
            st = f["state"][:].astype(np.float32)
            tele = f["teleport"][:].astype(bool)
            trapped = f["trapped"][:].astype(bool)
            lens = f["ep_len"][:].astype(np.int64)
        n = len(st) if ENC_ROWS is None else ENC_ROWS
        self.Z = encode_all(self.wm, data._h5()["pixels"], n)
        self.D = self.Z.shape[1]
        print(f"[{self.arm}] encoded {n} TRAIN rows (D {self.D}) in {time.time() - t0:.0f}s", flush=True)
        ep = data.ep_idx[:n]
        end_row = (np.cumsum(lens) - 1)[ep]
        r = np.arange(n - 2)
        ok = (ep[r] == ep[r + 2]) & ~tele[r] & ~tele[r + 1]
        self.starts = torch.from_numpy(r[ok]).to(DEV)
        self.goal_rows = torch.from_numpy(np.flatnonzero(~trapped[:n])).to(DEV)
        self.end_row = torch.from_numpy(np.minimum(end_row, n - 1)).to(DEV)
        self.trapped = torch.from_numpy(trapped[:n]).to(DEV)
        self.XY = torch.from_numpy(st[:n, :2]).to(DEV)
        self.ACT = torch.from_numpy(data.act_rows[:n]).to(DEV)
        self.xy_mu, self.xy_sd = self.XY.mean(0), self.XY.std(0)
        self.a_mu, self.a_sd = data.act_mean.to(DEV), data.act_std.to(DEV)
        self.a_zero = ((torch.zeros(1, 10, device=DEV) - self.a_mu) / self.a_sd)[0]
        fit = np.sort(np.random.default_rng(0).choice(np.intersect1d(data.train_starts, np.arange(n)), N_FIT,
                                                      replace=False))
        fit_t = torch.from_numpy(fit).to(DEV)
        krr = pe.KRR().fit(self.Z[fit_t].double(), self.XY[fit_t].double(), np.random.default_rng(1))
        self.probe = FastProbe(krr)
        hold = torch.from_numpy(np.random.default_rng(2).choice(r[ok], 4000, replace=False)).to(DEV)
        perr = (self.probe(self.Z[hold]) - self.XY[hold]).norm(dim=1)
        self.probe_info = {"c": krr.c, "alpha": krr.a, "train_rows_err_mean": float(perr.mean()),
                           "train_rows_err_p99": float(perr.quantile(0.99))}
        print(f"[{self.arm}] probe {self.probe_info} | {len(self.starts)} starts, K {self.K}", flush=True)
        fd = 2 * self.D + 6
        self.actor, self.critic, self.critic_t = Actor(fd).to(DEV), Net(fd, 1).to(DEV), Net(fd, 1).to(DEV)
        self.critic_t.load_state_dict(self.critic.state_dict())
        for p in self.critic_t.parameters():
            p.requires_grad_(False)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=LR_A, eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=LR_C, eps=1e-5)
        self.ret_scale = None
        self.gen = torch.Generator(device=DEV).manual_seed(0)
        self.ar3 = torch.arange(H, device=DEV)
        self.compiled = self._compile() if COMPILE else []
        cfg = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, list))}
        (self.dir / "config.json").write_text(json.dumps({"spec": spec, "arm": self.arm, "K": self.K,
                                                          "probe": self.probe_info, "compiled": self.compiled,
                                                          "constants": cfg}, indent=1))

    def _compile(self):
        """torch.compile, in place (nn.Module.compile, as fmjepa/lewm_fm.py --compile trained the flow models), the
        world model's predictor modules and the actor / critic MLPs. A warm-up at the shapes used here (batch B for
        training, evaluation batches of 48 / 7 / 1, with and without gradients) compiles them now; any error reverts
        all of them to eager (logged), so the run never depends on the compiler. Same numbers up to float rounding."""
        names = [k for k in ("predictor", "pred_flow", "action_encoder") if isinstance(getattr(self.wm.m, k, None), nn.Module)]
        mods = [getattr(self.wm.m, k) for k in names] + [self.actor.net, self.critic, self.critic_t]
        names += ["actor", "critic", "critic_target"]
        dyn = torch._dynamo.config
        setattr(dyn, "recompile_limit" if hasattr(dyn, "recompile_limit") else "cache_size_limit", 64)
        t0 = time.time()
        try:
            for m in mods:
                m.compile()
            fd = 2 * self.D + 6
            for n in (B, 48, 7, 1):
                r = self.starts[:n]
                zh, act = self.Z[r[:, None] + self.ar3], self.ACT[r[:, None] + self.ar3]
                with torch.no_grad(), torch.autocast(**AMP):
                    self.wm.step(zh, act, torch.randn(zh.shape, device=DEV)).float()
                f = torch.randn(T + 1, n, fd, device=DEV)
                with torch.no_grad():
                    self.critic_t(f), self.critic(f[0]), self.actor.dist(f[0]), self.actor.mode(f[0])
                d = self.actor.dist(f[:-1])
                (d.log_prob(torch.zeros(T, n, 2, device=DEV)).sum() + self.critic(f[:-1]).sum()).backward()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            for m in mods:
                m._compiled_call_impl = None
            names = []
            print(f"[{self.arm}] torch.compile FAILED, running eager: {type(e).__name__}: {str(e)[:400]}", flush=True)
        for m in (self.actor, self.critic):
            m.zero_grad(set_to_none=True)
        if names:
            print(f"[{self.arm}] compiled {names} in {time.time() - t0:.0f}s (warm-up at batch {B}, 48, 7, 1)", flush=True)
        return names

    def feats(self, z, zp, p, g):
        return torch.cat([z, z - zp, (p - self.xy_mu) / self.xy_sd, (g - self.xy_mu) / self.xy_sd,
                          (g - p) / self.xy_sd], -1)

    def wm_step(self, zh, act):
        noise = torch.randn(zh.shape, device=DEV, generator=self.gen)
        with torch.autocast(**AMP):
            return self.wm.step(zh, act, noise).float()

    def act_in(self, a):  # executed 2-d action -> the model's normalised 10-d action (held for 5 steps)
        return (a.clamp(-1, 1).repeat(1, 5) - self.a_mu) / self.a_sd

    def sample_goals(self, r):
        n = len(r)
        k = torch.randint(1, FUT_MAX + 1, (n,), device=DEV, generator=self.gen)
        fut = torch.minimum(r + 2 + k, self.end_row[r + 2])
        rnd = self.goal_rows[torch.randint(len(self.goal_rows), (n,), device=DEV, generator=self.gen)]
        use_f = (torch.rand(n, device=DEV, generator=self.gen) < P_FUTURE) & ~self.trapped[fut]
        return self.XY[torch.where(use_f, fut, rnd)]

    @torch.no_grad()
    def imagine(self, zh, ah, g, steps, policy="sample"):
        """zh (n,3,D) history latents, ah (n,2,10) history actions, g (n,2) goals -> features (steps+1,n,F), actions
        (steps,n,2), rewards (steps,n), positions (steps+1,n,2)"""
        p = self.probe(zh[:, -1])
        F_, A_, R_, P_ = [], [], [], [p]
        for _ in range(steps):
            f = self.feats(zh[:, -1], zh[:, -2], p, g)
            if policy == "sample":
                d = self.actor.dist(f)
                a = d.mean + d.stddev * torch.randn(d.mean.shape, device=DEV, generator=self.gen)
            else:
                a = self.actor.mode(f)
            act = torch.cat([ah, self.act_in(a)[:, None]], 1)
            zn = self.wm_step(zh, act)
            pn = self.probe(zn)
            F_.append(f)
            A_.append(a)
            R_.append(((pn - g).norm(dim=-1) <= GOAL_R).float())
            P_.append(pn)
            zh, ah, p = torch.cat([zh[:, 1:], zn[:, None]], 1), act[:, 1:], pn
        F_.append(self.feats(zh[:, -1], zh[:, -2], p, g))
        return torch.stack(F_), torch.stack(A_), torch.stack(R_), torch.stack(P_)

    @staticmethod
    def jump_stats(P, alive=None):
        """P (steps+1, n, 2) decoded positions -> per-rollout jump flags and where the first jump lands"""
        d = (P[1:] - P[:-1]).norm(dim=-1)  # (steps, n)
        j = d > 2.0
        if alive is not None:
            j = j & (alive > 0)
        anyj = j.any(0)
        first = j.float().argmax(0)
        land = P[first + 1, torch.arange(P.shape[1], device=P.device)]  # (n, 2)
        dex = (land[:, None] - torch.as_tensor(EXIT_XY, device=P.device, dtype=land.dtype)[None]).norm(dim=-1)
        near = dex.min(1)
        lab = torch.where(near.values <= 2.0, near.indices, torch.full_like(near.indices, 3))  # 3 = no exit (invalid)
        counts = [int(((lab == e) & anyj).sum()) for e in range(4)]
        return anyj, counts

    def update(self, upd):
        r = self.starts[torch.randint(len(self.starts), (B,), device=DEV, generator=self.gen)]
        zh = self.Z[r[:, None] + self.ar3]
        ah = self.ACT[r[:, None] + self.ar3[:2]]
        g = self.sample_goals(r)
        F_, A_, R_, P_ = self.imagine(zh, ah, g, T)
        valid = ((P_[0] - g).norm(dim=-1) > GOAL_R).float()
        alive = torch.cumprod(torch.cat([torch.ones_like(R_[:1]), 1 - R_[:-1]], 0), 0) * valid[None]  # (T, B)
        with torch.no_grad():
            vt = self.critic_t(F_).squeeze(-1)  # (T+1, B)
            ret = torch.empty_like(R_)
            nxt = vt[-1]
            for t in reversed(range(T)):
                nxt = R_[t] + GAMMA * (1 - R_[t]) * ((1 - LAM) * vt[t + 1] + LAM * nxt)
                ret[t] = nxt
            rv = ret[alive > 0]
            rng_ = (torch.quantile(rv, 0.95) - torch.quantile(rv, 0.05)).item() if rv.numel() > 1 else 0.0
            self.ret_scale = rng_ if self.ret_scale is None else 0.99 * self.ret_scale + 0.01 * rng_
        wsum = alive.sum().clamp_min(1.0)
        v = self.critic(F_[:-1]).squeeze(-1)
        closs = (alive * (v - ret) ** 2).sum() / wsum
        self.opt_c.zero_grad(set_to_none=True)
        closs.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_c.step()
        d = self.actor.dist(F_[:-1])
        logp, ent = d.log_prob(A_).sum(-1), d.entropy().sum(-1)
        adv = (ret - v.detach()) / max(1.0, self.ret_scale)
        aloss = -(alive * (adv * logp + ETA * ent)).sum() / wsum
        self.opt_a.zero_grad(set_to_none=True)
        aloss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_a.step()
        with torch.no_grad():
            for pt, p in zip(self.critic_t.parameters(), self.critic.parameters()):
                pt.lerp_(p, TAU)
        if upd % LOG_EVERY == 0 or upd == 1:
            with torch.no_grad():
                anyj, counts = self.jump_stats(P_, alive)
                vb = valid > 0
                return {"upd": upd, "closs": closs.item(), "aloss": aloss.item(), "ret_scale": self.ret_scale,
                        "ret0": ret[0][vb].mean().item(), "v0": v[0][vb].mean().item(),
                        "imag_success_T": (R_.sum(0)[vb] > 0).float().mean().item(),
                        "valid_starts": vb.float().mean().item(), "entropy": ent.mean().item(),
                        "std": d.stddev.mean().item(), "jump_rate": anyj[vb].float().mean().item(),
                        "jump_land_17": counts[0], "jump_land_61": counts[1], "jump_land_610": counts[2],
                        "jump_land_none": counts[3]}
        return None

    @torch.no_grad()
    def evaluate(self, upd, n_ep, base):
        self.actor.eval()
        episodes = [(task, s, "policy") for task in TASKS for s in seeds(task, n_ep, base)]
        zprev = torch.zeros(self.vec.n_slots, self.D, device=DEV)
        starts = {t: [] for t in TASKS}

        def policy(frames, goals, first, slots, tasks):
            fr = torch.from_numpy(frames).to(DEV).permute(0, 3, 1, 2)
            with torch.autocast(**AMP):
                z = self.wm.encode(to_img(fr, DEV, size=112)).float()
            s = torch.from_numpy(slots).to(DEV)
            fst = torch.from_numpy(first).to(DEV)
            zp = torch.where(fst[:, None], z, zprev[s])
            zprev[s] = z
            g = torch.from_numpy(goals).float().to(DEV)
            for i in np.flatnonzero(first):  # start frames for the imagined runs below
                if len(starts[int(tasks[i])]) < IMAG_STARTS:
                    starts[int(tasks[i])].append((z[i].clone(), g[i].clone()))
            return self.actor.mode(self.feats(z, zp, self.probe(z), g)).cpu().numpy()

        t0 = time.time()
        res = self.vec.run(episodes, policy)
        real = summarize(res)
        imag = {}
        for task in TASKS:
            if not starts[task]:
                continue
            z0 = torch.stack([z for z, _ in starts[task]])
            g = torch.stack([g for _, g in starts[task]])
            zh = z0[:, None].repeat(1, H, 1)
            ah = self.a_zero[None, None].repeat(len(z0), 2, 1)
            F_, _, R_, P_ = self.imagine(zh, ah, g, IMAG_LEN, policy="mode")
            alive = torch.cumprod(torch.cat([torch.ones_like(R_[:1]), 1 - R_[:-1]], 0), 0)
            anyj, counts = self.jump_stats(P_, alive)
            succ = (R_.sum(0) > 0).float()
            imag[task] = {"n": len(z0), "success": succ.mean().item(), "jump_rate": anyj.float().mean().item(),
                          "jump_land": dict(zip(("(1,7)", "(6,1)", "(6,10)", "none"), counts)),
                          "value_start": self.critic(F_[0]).squeeze(-1).mean().item()}
        n_im = sum(v["n"] for v in imag.values())
        imag_all = {"n": n_im, "success": sum(v["success"] * v["n"] for v in imag.values()) / max(1, n_im),
                    "jump_rate": sum(v["jump_rate"] * v["n"] for v in imag.values()) / max(1, n_im)}
        out = {"upd": upd, "arm": self.arm, "spec": self.spec, "K": self.K, "n_ep_per_task": n_ep,
               "final": upd == N_UPD, "real": real, "imagined": imag_all, "imagined_per_task": imag,
               "sec": time.time() - t0, "episodes": res}
        (self.dir / f"eval_{upd}.json").write_text(json.dumps(out, indent=1))
        print(f"[{self.arm}] eval @{upd}: success {real['success']:.3f} {[round(real['per_task'][str(t)]['success'], 2) for t in TASKS]} "
              f"| teleport {real['teleport_rate']:.2f} trapped {real['trapped_rate']:.2f} | imagined success "
              f"{imag_all['success']:.2f} jump {imag_all['jump_rate']:.2f} | {out['sec']:.0f}s", flush=True)
        self.actor.train()

    def train(self):
        log = open(self.dir / "train_log.csv", "w", newline="")
        w = None
        t0 = time.time()
        for upd in range(1, N_UPD + 1):
            row = self.update(upd)
            if row is not None:
                row["sec"] = time.time() - t0
                if w is None:
                    w = csv.DictWriter(log, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                log.flush()
                if upd % (LOG_EVERY * 8) == 0 or upd == 1:
                    print(f"[{self.arm}] upd {upd} | ret0 {row['ret0']:.3f} v0 {row['v0']:.3f} imagT "
                          f"{row['imag_success_T']:.3f} ent {row['entropy']:.2f} std {row['std']:.2f} jump "
                          f"{row['jump_rate']:.3f} | {row['sec'] / upd * 1000:.0f} ms/upd", flush=True)
            if upd in EVAL_AT or (CKPT_EVERY and upd % CKPT_EVERY == 0):
                torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "upd": upd,
                            "K": self.K, "spec": self.spec}, self.dir / f"ac_{upd}.pt")
            if upd in EVAL_AT and (FINAL_EVAL if upd == N_UPD else MID_EVAL):
                final = upd == N_UPD
                self.evaluate(upd, N_EP_FINAL if final else N_EP_MID, SEED_FINAL if final else SEED_MID)
        log.close()
        self.vec.close()


def summarize(res):
    def block(rs):
        n = len(rs)
        k = sum(r["success"] for r in rs)
        tele = [r for r in rs if r["teleports"] > 0]
        exits = [0, 0, 0]
        for r in rs:
            for e in r["exits"]:
                exits[e] += 1
        steps = [r["success_step"] for r in rs if r["success"]]
        return {"n": n, "success": k / max(1, n), "success_ci": wilson(k, n), "teleport_rate": len(tele) / max(1, n),
                "trapped_rate": sum(r["trapped"] for r in rs) / max(1, n), "exits": exits,
                "success_if_teleported": (sum(r["success"] for r in tele) / len(tele)) if tele else None,
                "success_steps_mean": float(np.mean(steps)) if steps else None}
    out = block(res)
    out["per_task"] = {str(t): block([r for r in res if r["task"] == t]) for t in TASKS}
    return out


def train(spec, out):
    Trainer(spec, out).train()


def experts(out):
    vec = VecEnv(WORKERS, 4 * SLOTS)
    res = {}
    for kind in ("expert_naive", "expert_avoid"):
        t0 = time.time()
        eps = [(task, s, kind) for task in TASKS for s in seeds(task, N_EP_FINAL, SEED_FINAL)]
        r = vec.run(eps)
        res[kind] = {"real": summarize(r), "episodes": r}
        s = res[kind]["real"]
        print(f"{kind}: success {s['success']:.3f} {[round(s['per_task'][str(t)]['success'], 2) for t in TASKS]} | "
              f"teleport {s['teleport_rate']:.2f} trapped {s['trapped_rate']:.2f} | {time.time() - t0:.0f}s", flush=True)
    vec.close()
    (out / "experts.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- 4. tables and figures
def table(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    tab_dir = out / "tables" if SMOKE else REPO / "v2/paper_data/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    INK, MUTED, GRID = "#52514E", "#898781", "#E6E4DF"
    COL = {"LeWM": "#2A78D6", "seq-flow": "#EB6834", "DF seq-flow": "#1BAF7A"}
    REF = {"expert_avoid": ("oracle, avoids teleporters", INK, (0, (4, 2))),
           "expert_naive": ("oracle, takes teleporters", MUTED, (0, (1, 1.5)))}
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "lines.linewidth": 1.5, "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42})

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"{name}.{ext}")
        plt.close(fig)

    series = []  # (label, run folder): each arm at its chosen K, then its K-override runs (AC_K) as "<arm> K=<k>"
    for arm, spec in SPECS.items():
        series.append((arm, out / run_name(spec)))
        if arm != "LeWM":
            for d in sorted(out.glob(run_name(spec) + "_K*")):
                lab = f"{arm} K={d.name.rsplit('_K', 1)[1]}"
                COL[lab] = {"seq-flow": "#A8431A", "DF seq-flow": "#0E7A52"}[arm]  # darker shade of the arm's colour
                series.append((lab, d))
    LABELS = [lab for lab, _ in series]
    ev = {lab: sorted((json.loads(p.read_text()) for p in d.glob("eval_*.json")), key=lambda e: e["upd"])
          for lab, d in series}
    ref = json.loads((out / "experts.json").read_text()) if (out / "experts.json").exists() else {}
    ks = json.loads((out / "ksel.json").read_text()) if (out / "ksel.json").exists() else None

    # --- K selection
    if ks:
        rows = []
        for arm, d in ks["arms"].items():
            for k, r in d.items():
                b, ro = r["jump"], r["rollout"]
                rows.append({"arm": arm, "K": k, "chosen": ks["chosen"].get(arm) == (int(k) if k != "-" else None),
                             "jump ES/mean copy": b["es_over_mean_copy"], "valid": b["valid"],
                             "windows >=2 exits": b["windows_2plus_exits"], "exit-share TV": b["exit_share_tv"],
                             "rollout ES h1": ro["es"][0], "rollout ES h5": ro["es"][min(4, len(ro["es"]) - 1)],
                             "rollout ES h10": ro["es"][min(9, len(ro["es"]) - 1)], "rollout ES h15": ro["es"][-1],
                             "copy h15": ro["copy"][-1], "ms/step (B 1024)": r["ms_per_step_b1024"]})
        write_table(rows, tab_dir / "ac_ksel", f"K selection rule (fixed before results): {ks['rule']}. VAL data. "
                    "ES in maze units (rollout) or relative to the mean copy distance (jump windows).")
        fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.6))
        for arm in ("seq-flow", "DF seq-flow"):
            if arm not in ks["arms"]:
                continue
            d = ks["arms"][arm]
            K = [int(k) for k in d]
            for a, f in zip(ax, (lambda r: r["jump"]["es_over_mean_copy"], lambda r: r["rollout"]["es"][-1],
                                 lambda r: r["ms_per_step_b1024"])):
                a.plot(K, [f(d[str(k)]) for k in K], "o-", color=COL[arm], ms=3.5, mec="white", mew=0.6, label=arm)
                c = ks["chosen"][arm]
                a.plot([c], [f(d[str(c)])], "o", ms=8, mfc="none", mec=COL[arm], mew=1.2)
        if "LeWM" in ks["arms"]:
            r = ks["arms"]["LeWM"]["-"]
            for a, v in zip(ax[:2], (r["jump"]["es_over_mean_copy"], r["rollout"]["es"][-1])):
                a.axhline(v, color=COL["LeWM"], lw=1.0, ls=(0, (4, 2)), label="LeWM (deterministic)")
        for a, t in zip(ax, ("jump windows: ES / mean copy", f"{T_ROLL}-step rollout: ES (maze units)",
                             "ms per imagined step (B 1024)")):
            a.set_xscale("log", base=2)
            a.set_xticks(list(KS))
            a.set_xticklabels([str(k) for k in KS])
            a.set_xlabel("flow steps K")
            a.set_title(t)
        h = [Line2D([], [], color=COL[a], marker="o", ms=3.5, mec="white") for a in ("seq-flow", "DF seq-flow")]
        h += [Line2D([], [], color=COL["LeWM"], ls=(0, (4, 2))), Line2D([], [], color=INK, marker="o", ls="", ms=8,
                                                                         mfc="none")]
        fig.legend(h, ["seq-flow", "DF seq-flow", "LeWM (deterministic)", "chosen K"], loc="center left",
                   bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        save(fig, "ac_ksel")

    # --- final table
    rows = []
    for arm in LABELS:
        if not ev[arm]:
            continue
        e = ev[arm][-1]
        rows.append(final_row(arm, e["real"], e["upd"], e.get("K"), e["imagined"]))
    for kind, (lab, _, _) in REF.items():
        if kind in ref:
            rows.append(final_row(lab, ref[kind]["real"], None, None, None))
    if rows:
        write_table(rows, tab_dir / "ac_final", "Real-environment success on OGBench pointmaze-teleport tasks 1-5 "
                    f"({N_EP_FINAL} episodes per task, seeds shared by all rows; 95% Wilson interval). teleport = "
                    "episodes that entered a teleporter; trapped = episodes that ended in the sealed (1,7) room; "
                    "imagined = the same policy inside its own world model from the same start frames.")
    # --- over training
    rows = []
    for arm in LABELS:
        for e in ev[arm]:
            rows.append({"arm": arm, "update": e["upd"], "episodes per task": e["n_ep_per_task"],
                         "success": e["real"]["success"], "ci lo": e["real"]["success_ci"][0],
                         "ci hi": e["real"]["success_ci"][1], "teleport": e["real"]["teleport_rate"],
                         "trapped": e["real"]["trapped_rate"], "imagined success": e["imagined"]["success"],
                         "imagined jump": e["imagined"]["jump_rate"],
                         **{f"task {t}": e["real"]["per_task"][str(t)]["success"] for t in TASKS}})
    if rows:
        write_table(rows, tab_dir / "ac_over_training", "Real-environment evaluations during actor-critic training.")

    if not any(ev.values()):
        return
    # figure 1: success over training (+ references), teleport and trapped rates
    fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.6))
    for arm in LABELS:
        if not ev[arm]:
            continue
        u = [e["upd"] for e in ev[arm]]
        for a, key in zip(ax, ("success", "teleport_rate", "trapped_rate")):
            y = [e["real"][key] for e in ev[arm]]
            a.plot(u, y, "o-", color=COL[arm], ms=3.5, mec="white", mew=0.6, label=arm)
        lo, hi = ev[arm][-1]["real"]["success_ci"]
        ax[0].plot([u[-1]] * 2, [lo, hi], color=COL[arm], lw=1.0)
    for kind, (lab, c, ls) in REF.items():
        if kind in ref:
            for a, key in zip(ax, ("success", "teleport_rate", "trapped_rate")):
                a.axhline(ref[kind]["real"][key], color=c, lw=1.0, ls=ls, label=lab)
    for a, t in zip(ax, ("success rate", "episodes entering a teleporter", "episodes ending trapped in (1,7)")):
        a.set_title(t)
        a.set_xlabel("actor-critic updates")
        a.set_ylim(-0.03, 1.03)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "ac_success")
    # figure 2: per-task success at the end, arms + references
    labels = [a for a in LABELS if ev[a]] + [k for k in REF if k in ref]
    fig, a = plt.subplots(figsize=(7.0, 2.6))
    wbar = 0.8 / max(1, len(labels))
    for i, lab in enumerate(labels):
        real = ev[lab][-1]["real"] if lab in ev else ref[lab]["real"]
        y = [real["per_task"][str(t)]["success"] for t in TASKS]
        ci = [real["per_task"][str(t)]["success_ci"] for t in TASKS]
        x = np.arange(len(TASKS)) + (i - (len(labels) - 1) / 2) * wbar
        c = COL.get(lab, REF.get(lab, (None, MUTED))[1])
        a.bar(x, y, width=wbar * 0.92, color=c, edgecolor="white", linewidth=0.8,
              hatch=None if lab in COL else ("////" if lab == "expert_naive" else None),
              label=lab if lab in COL else REF[lab][0])
        err = np.clip([np.array(y) - [c_[0] for c_ in ci], np.array([c_[1] for c_ in ci]) - np.array(y)], 0, None)
        a.errorbar(x, y, yerr=err, fmt="none",  # clip: at 0 or 1 the Wilson bound misses y by rounding (orange-town)
                   ecolor=INK, elinewidth=0.7, capsize=1.5)
    a.set_xticks(np.arange(len(TASKS)))
    a.set_xticklabels([f"task {t}" for t in TASKS])
    a.set_ylabel("success rate")
    a.set_ylim(0, 1.05)
    a.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "ac_tasks")
    # figure 3: imagined vs real at the end
    arms = [a for a in LABELS if ev[a]]
    fig, ax = plt.subplots(1, 2, figsize=(max(6.4, 1.8 * len(arms)), 2.6))
    x = np.arange(len(arms))
    for a, (k_im, k_re, t) in zip(ax, (("success", "success", "success rate"),
                                       ("jump_rate", "teleport_rate", "episodes with a teleport jump"))):
        im = [ev[arm][-1]["imagined"][k_im] for arm in arms]
        re_ = [ev[arm][-1]["real"][k_re] for arm in arms]
        a.bar(x - 0.18, im, width=0.34, color=[COL[arm] for arm in arms], alpha=0.45, edgecolor="white")
        a.bar(x + 0.18, re_, width=0.34, color=[COL[arm] for arm in arms], edgecolor="white")
        for xi, v in zip(x - 0.18, im):
            a.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        for xi, v in zip(x + 0.18, re_):
            a.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks(x)
        a.set_xticklabels(arms, rotation=20 if len(arms) > 3 else 0, ha="right" if len(arms) > 3 else "center")
        a.set_ylim(0, 1.12)
        a.set_title(t)
    h = [plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.45), plt.Rectangle((0, 0), 1, 1, color=MUTED)]
    fig.legend(h, ["imagined (own world model)", "real environment"], loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "ac_imagined_vs_real")
    # figure 4: training curves
    keys = (("imag_success_T", f"imagined goal reached within {T} steps"), ("v0", "critic value at the start"),
            ("jump_rate", f"imagined rollouts with a jump ({T} steps)"), ("entropy", "policy entropy"))
    fig, ax = plt.subplots(1, 4, figsize=(11.0, 2.4))
    for arm, d in series:
        p = d / "train_log.csv"
        if not p.exists():
            continue
        rs = list(csv.DictReader(open(p)))
        u = np.array([float(r["upd"]) for r in rs])
        for a, (k, t) in zip(ax, keys):
            a.plot(u, [float(r[k]) for r in rs], color=COL[arm], lw=1.0, label=arm)
            a.set_title(t)
            a.set_xlabel("updates")
    ax[0].legend()
    fig.tight_layout()
    save(fig, "ac_train_curves")


def final_row(name, real, upd, K, imag):
    r = {"policy": name, "updates": upd, "K": K, "success": real["success"], "ci lo": real["success_ci"][0],
         "ci hi": real["success_ci"][1]}
    r.update({f"task {t}": real["per_task"][str(t)]["success"] for t in TASKS})
    r.update({"teleport": real["teleport_rate"], "trapped": real["trapped_rate"],
              "success if teleported": real["success_if_teleported"], "steps to success": real["success_steps_mean"],
              "exits (1,7)/(6,1)/(6,10)": "/".join(str(v) for v in real["exits"]),
              "imagined success": None if imag is None else imag["success"],
              "imagined jump": None if imag is None else imag["jump_rate"]})
    return r


def write_table(rows, stem, note):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
    Path(f"{stem}.md").write_text("\n".join(md) + "\n\n" + note + "\n")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    out = Path(args[-1])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    if mode == "ksel":
        ksel(out)
    elif mode == "train":
        train(args[0], out)
    elif mode == "experts":
        experts(out)
    elif mode == "table":
        table(out)
    else:
        raise SystemExit(f"unknown mode {mode}")
