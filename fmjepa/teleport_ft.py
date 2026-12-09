"""DF wall-correction pilot: one round of a Dreamer-style loop for the DF seq-flow teleport world model (the user,
2026-12-07: add the environment to the loop "so that if the model hallucinates going through wall the world will get
corrected"; DF only first; "What about like 50?" episodes; two fine-tuning variants, "Do this and see what works better").

Order (each step's rule fixed here, before any result):
0. pi0 = DF's actor-critic trained in the frozen offline DF model WM0 (TA5_dfseqflow_lam0.16, K = 2; job foosha,
   v2/runs/teleport_ac/AC_TA5_dfseqflow_lam0.16/ac_15000.pt; real success 0.406, imagined 1.00).
1. collect (mode collect): real OGBench episodes rendered exactly like the training data (teleport_env._collect_worker):
   N_POLICY = 50 with pi0 (sampled actions, as in imagination training) from a random open cell to a random vertex-cell
   goal, ending at the goal, after 10 decisions in a row that each move < 0.2 units (stuck), or after 200 decisions;
   N_EXPLORE = 100 with a random unit direction held 10 decisions, 100 decisions (wall contacts all over the maze).
   The last 10% of each kind (5 + 10 episodes) are held out. Written in the training-data layout to
   $STABLEWM_HOME/datasets/pointmaze_teleport_ar5_ftdf_{train,val}.h5 (+ OUT/collect.json).
2. finetune A | B (mode finetune V): WM0 -> WM1, encoder + BatchNorm projector frozen (eval mode: the latents, the
   position probe and pi0's inputs stay valid; V-JEPA 2-AC trains only its predictor on interaction data), the training
   loss of lewm_fm.train_loss (the flow loss; SIGReg acts only on the frozen encoder, so it is dropped), DF's own
   history noise. 4,000 steps x batch 128 = 109 windows of the original TRAIN loader + 19 (15%) of the new data. AdamW
   (weight decay 1e-3), learning rate 5e-5 (= DF's training maximum: AdaJEPA adapts at its training rate; Ibrahim et
   al. 2024 re-warm to about the original maximum), 1% linear warm-up, cosine to 0.1 x. Gradient clip 1.0, bf16.
     A: the whole predictor (pred_flow, action encoder, DF's history-level embedding)
     B: AdaJEPA-style: the predictor's first and last blocks + its output layers (out_ada, out) + the action encoder
   Checkpoints $FMJEPA_CKPT/TA5_dfseqflow_lam0.16_ft{A,B}.pt (spec names for teleport_ac.py).
3. gate (mode gate): WM0, A, B at K = 2 on
   - wall push: drift analysis' wall set (VAL windows next to a wall, a unit action into it for 20 decisions, true
     positions from OGBench's simulator; teleport_drift.py's windows and seeds): mean displacement along the push at
     step 20 (WM0 5.64 in job ohara, true 1.50)
   - exit prediction: the VAL jump windows of the K selection (pe.branching, true actions): valid share, exit-share TV
   - recorded-action drift (drift analysis' 512 windows without a teleport, 100 decisions): position ES (reported)
   - held-out new episodes: 15-step open-loop rollouts with their recorded actions, position ES (8 samples)
   - pi0 inside the model: imagined success from the real start frames of OGBench's 5 tasks (32 per task, the final
     check seeds), 200 decisions (reported; WM0 ~1.00, real 0.41)
   PASS = wall displacement at step 20 < 3.0 AND valid >= WM0's - 0.05 AND TV <= WM0's + 0.05. Winner = the passing
   variant with the lower held-out ES (mean over the 15 steps); tie -> B (fewer trained parameters). No pass -> exit 3,
   no actor-critic. OUT/gate.json, OUT/winner.txt, v2/paper_data/teleport/ft_gate.{csv,md}.
4. (teleport_ac_run.py train <winner>) pi1 from scratch with pi0's exact recipe in WM1; real checks in a CPU job.
5. report (mode report RUN_DIR): pi0 vs pi1 at 3,750 / 7,500 / 11,250 / 15,000 updates -> ft_ac.{csv,md,png}.
Positions come from one RBF probe fit on WM0's latents (8,000 TRAIN rows, as the K selection / actor-critic); the
encoder is frozen and checked to be identical, so the same probe decodes WM0, A and B.
SMOKE=1: tiny sizes, names with "ftsmoke", gate not enforced (A), outputs under OUT.
FT_ARM = df (default) | seqflow | lewm picks the world model (the same procedure for each; LeWM is fine-tuned with its own
model class and its own training loss, le-wm lejepa_forward). FT_DISTILL = beta of the anchor (round 1b: 1.0).
FT_ROUND = 2: the Dreamer-style second round (the user, 2026-12-08: "sure on 1 a6000 put all three dreamer style"),
rules fixed here before any result:
  - start model WM1 = round 1's variant A (DF / seq-flow: the gate's winner; LeWM: the user's decision), collector pi1 =
    the actor-critic trained in WM1 (ac_15000.pt); collection exactly as round 1 (50 pi1 + 100 exploration episodes,
    random starts, new seeds), data pointmaze_teleport_ar5_ftr2<arm>
  - fine-tune WM1 -> WM2, variant A only, the same recipe (4,000 steps, 109 original + 19 real windows, anchor beta to
    the start model = WM1, LwF's "previous model"); the 19 real windows are drawn uniformly from EVERY real episode
    collected so far (rounds 1 + 2; Dreamer's uniform replay), so the steps per newly collected row stay as in round 1
  - gate: measured (WM0, WM1, WM2; pi1's imagined success in each), not enforced: Dreamer has no gate; pi2 is trained
    for every arm (pi1's exact recipe from scratch) and checked like pi1. "Works" = pi2's mean of the 4 real checks >
    pi1's.
usage (through teleport_ft_run.py): collect OUT | finetune OUT A|B | gate OUT | report OUT RUN_DIR"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("AC_COMPILE", "0")
import h5py  # noqa: E402
import hdf5plugin  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import lewm_fm as lfm  # noqa: E402
import probe_eval_teleport as pe  # noqa: E402
import teleport_ac as ac  # noqa: E402
import teleport_drift as td  # noqa: E402
import teleport_env as te  # noqa: E402
from lewm_data import FS, ActionNorm, StridedHDF5Dataset  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from train import to_img  # noqa: E402

REPO = ROOT.parent
DEV, AMP, H, SMOKE = ac.DEV, ac.AMP, ac.H, ac.SMOKE
# FT_ARM: which world model the round corrects (the same procedure for every arm; the user, 2026-12-08: "If this works
# submit 1 job with both seq flow and lewm"): spec, K for imagination, suffix of the data / table names
ARMS_CFG = {"df": ("TA5_dfseqflow_lam0.16", 2, "df"), "seqflow": ("TA5_seqflow_lam0.16", 2, "sf"),
            "lewm": ("lewm:TA5_lewm_lam0.13", None, "lw")}
ARM = os.environ.get("FT_ARM", "df")
BASE, K_AC, ASUF = ARMS_CFG[ARM]
LEWM = BASE.startswith("lewm:")  # LeWM's own model class (stable_worldmodel LeWM) and its own loss (le-wm lejepa_forward)
RUN0 = BASE.split(":", 1)[-1]
STEM = "" if ARM == "df" else f"_{ASUF}"  # table / figure name suffix (DF keeps round 1b's names)
PI0_DIR = REPO / f"v2/runs/teleport_ac/AC_{RUN0}"
PI0 = PI0_DIR / "ac_15000.pt"
TAG = "ftsmoke" if SMOKE else "ft"
# FT_DISTILL = beta > 0 (round 1b): + beta x self-distillation to the frozen WM0 on the replayed ORIGINAL windows (the
# predictor's x-prediction at the same noisy input, noise level, history noise and context as the student's pass;
# "Learning without Forgetting"-style functional anchor). Replay with true targets anchors a stochastic transition only
# through one sampled outcome per window, so a few repeated new samples can tilt its distribution (round 1, variant A:
# exits toward (1,7)); the teacher's prediction is the low-variance anchor for every replayed transition, without
# knowing which ones are stochastic. The new windows keep the plain flow loss: they change the model where the
# original data has no say (wall contacts).
DISTILL = float(os.environ.get("FT_DISTILL", 0.0))
DTAG = "d" if DISTILL > 0 else ""
ROUND = int(os.environ.get("FT_ROUND", 1))
assert ROUND in (1, 2)
RTAG = "" if ROUND == 1 else f"_r{ROUND}"
FT_RUN = {v: f"{RUN0}_{TAG}{DTAG}{v}{RTAG}" for v in "AB"}  # checkpoint file (flows) / checkpoint folder (LeWM)
FT_NAME = {v: ("lewm:" if LEWM else "") + FT_RUN[v] for v in "AB"}  # model specs (teleport_ac.load_wm)
DATA = f"pointmaze_teleport_ar5_{TAG}{'' if ROUND == 1 else f'r{ROUND}'}{ASUF}"  # this round's data (DF: rounds 1 / 1b)
# round 1's outputs (always the real ones, also in a smoke run): its corrected model, its pi1, its data
R1_OUT = REPO / {"df": "v2/runs/teleport_ft2", "seqflow": "v2/runs/teleport_ft2_sf", "lewm": "v2/runs/teleport_ft2_lw"}[ARM]
R1_RUN = f"{RUN0}_ftdA"
R1_SPEC = ("lewm:" if LEWM else "") + R1_RUN
PI1_DIR = R1_OUT / f"AC_{R1_RUN}"
START = BASE if ROUND == 1 else R1_SPEC  # the model this round corrects (and the teacher of the anchor)
COLLECTOR_DIR = PI0_DIR if ROUND == 1 else PI1_DIR
COLLECTOR = COLLECTOR_DIR / "ac_15000.pt"
CLAB = "pi0" if ROUND == 1 else "pi1"  # the collecting policy
NEW_DATA = [DATA] if ROUND == 1 else [f"pointmaze_teleport_ar5_ft{ASUF}", DATA]  # every real episode so far, uniformly
VARIANTS = "AB" if ROUND == 1 else "A"
LEWM_CKPTS = Path(os.environ.get("STABLEWM_HOME", Path.home() / ".stable_worldmodel")) / "checkpoints"
DSETS = Path(os.environ.get("STABLEWM_HOME", Path.home() / ".stable_worldmodel")) / "datasets"
N_POLICY, N_EXPLORE = (2, 2) if SMOKE else (50, 100)
N_VAL_POLICY, N_VAL_EXPLORE = (1, 1) if SMOKE else (5, 10)
SEED_POLICY, SEED_EXPLORE = 300000 + 20000 * (ROUND - 1), 310000 + 20000 * (ROUND - 1)
WORKERS, SLOTS = (2, 2) if SMOKE else (int(os.environ.get("FT_WORKERS", 12)), 13)
FT_STEPS = 20 if SMOKE else 4000
B_OLD, B_NEW = 109, 19
LR, WD, WARM, LR_END = 5e-5, 1e-3, 0.01, 0.1
M_S = 2 if SMOKE else 8
T_NEW = 5 if SMOKE else 15
N_IMAG, T_IMAG = (2, 10) if SMOKE else (32, 200)
WALL_MAX, VALID_DROP, TV_RISE = 3.0, 0.05, 0.05
UPDS = (3750, 7500, 11250, 15000)


# ----------------------------------------------------------------------------- shared pieces
def configure(model, a):
    """the training-time attributes lewm_fm.main sets from its arguments (same names and defaults)"""
    g = a.get
    model.tau_ctx, model.df_tau_min = g("tau_ctx", 1.0), g("df_tau_min", 0.0)
    model.history_mask_prob = g("history_mask_prob", 0.0)
    model.enc_fm_w = g("enc_fm", 1.0)
    model.pred_indep, model.s_per_sample = g("pred_indep", False), g("s_per_sample", False)
    model.flow_u, model.flow_beta = g("flow_u", False), g("flow_beta", 0.5)
    model.s_dist, model.s0_frac = g("s_dist", "uniform"), g("s0_frac", 0.0)
    model.flow_beta_enc = g("flow_beta_enc", None)
    model.enc_sw, model.enc_sw_max = g("enc_sw", 0.0), g("enc_sw_max", 20.0)
    if hasattr(model.pred_flow, "u_head"):
        model.pred_flow.u_detach = g("u_detach", False)
    model.enc_s0, model.enc_zero = g("enc_s0", False) or g("enc_zero", False), g("enc_zero", False)
    model.pred_loss = g("pred_loss", "x")
    model.path_grad = g("path_grad", False)
    model.pred_mse = g("pred_mse", 0.0)
    model.mse_detach = g("mse_detach", False)
    model.mse_uncert = g("mse_uncert", False)
    model.act_ada = g("seq_act_ada", False)
    assert not g("shortcut", False), "shortcut models need the EMA copy of lewm_fm.main"


def trainable(model, variant):
    """A: the whole predictor side (everything but the encoder and its projector). B (AdaJEPA-style): the predictor's
    first and last blocks, its output layers and the action encoder."""
    if LEWM:  # LeWM: ARPredictor (transformer) -> pred_proj (MLP with BatchNorm); Embedder action encoder
        tr = model.predictor.transformer
        mods = ([model.predictor, model.pred_proj, model.action_encoder] if variant == "A" else
                [tr.layers[0], tr.layers[-1], tr.norm, tr.output_proj, model.pred_proj, model.action_encoder])
    elif variant == "A":
        mods = [model.pred_flow, model.action_encoder] + ([model.tau_emb] if model.tau_emb is not None else [])
    else:
        pf = model.pred_flow
        mods = [pf.blocks[0], pf.blocks[-1], pf.out_ada, pf.out, model.action_encoder]
    model.requires_grad_(False)
    for m in mods:
        m.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def fit_probe(wm, data, tr_px):
    """RBF probe on WM0's latents of the K selection's 8,000 TRAIN rows (seeds as ksel / drift)"""
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))
    krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit), torch.from_numpy(tr_xy[fit]).to(DEV), np.random.default_rng(1))
    return krr, ac.FastProbe(krr), torch.from_numpy(tr_xy).float().to(DEV)


class Pi0:
    """pi0 (DF actor-critic, foosha) acting on rendered frames, as Trainer.evaluate's policy but with sampled actions"""

    def __init__(self, wm, probe, XY, data):
        ck = torch.load(COLLECTOR, map_location="cpu", weights_only=True)  # round 1: pi0 in WM0; round 2: pi1 in WM1
        assert ck["spec"] == START and ck["K"] == K_AC, (ck["spec"], ck["K"])
        self.wm, self.probe = wm, probe
        self.xy_mu, self.xy_sd = XY.mean(0), XY.std(0)
        self.a_mu, self.a_sd = data.act_mean.to(DEV), data.act_std.to(DEV)
        self.a_zero = ((torch.zeros(1, 10, device=DEV) - self.a_mu) / self.a_sd)[0]
        D = probe.Xs.shape[1]
        self.actor = ac.Actor(2 * D + 6).to(DEV)
        self.actor.load_state_dict(ck["actor"])
        self.actor.eval()
        self.zprev = {}
        self.gen = torch.Generator(device=DEV).manual_seed(1)

    def feats(self, z, zp, p, g):
        return torch.cat([z, z - zp, (p - self.xy_mu) / self.xy_sd, (g - self.xy_mu) / self.xy_sd,
                          (g - p) / self.xy_sd], -1)

    def act_in(self, a):
        return (a.clamp(-1, 1).repeat(1, 5) - self.a_mu) / self.a_sd

    @torch.no_grad()
    def __call__(self, frames, goals, first, slots, tasks):
        fr = torch.from_numpy(frames).to(DEV).permute(0, 3, 1, 2)
        with torch.autocast(**AMP):
            z = self.wm.encode(to_img(fr, DEV, size=112)).float()
        zp = torch.stack([z[i] if first[i] else self.zprev[int(s)] for i, s in enumerate(slots)])
        for i, s in enumerate(slots):
            self.zprev[int(s)] = z[i]
        g = torch.from_numpy(goals).float().to(DEV)
        d = self.actor.dist(self.feats(z, zp, self.probe(z), g))
        a = d.mean + d.stddev * torch.randn(d.mean.shape, device=DEV, generator=self.gen)
        return a.clamp(-1, 1).cpu().numpy()


def write_h5(path, eps):
    lens = np.array([len(e["qpos"]) for e in eps])
    N = int(lens.sum())
    qpos = np.concatenate([e["qpos"] for e in eps])
    qvel = np.concatenate([e["qvel"] for e in eps])
    a2 = np.concatenate([e["action2"] for e in eps])
    st = np.concatenate([qpos[:, :2], qvel[:, :2]], 1).astype(np.float32)
    i = np.floor((st[:, 1] + 6) / 4).astype(int)
    j = np.floor((st[:, 0] + 6) / 4).astype(int)
    tmp = path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("pixels", data=np.concatenate([e["frames"] for e in eps]), chunks=(1, te.RES, te.RES, 3),
                         **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
        f.create_dataset("action", data=np.tile(a2, (1, te.REPEAT)).astype(np.float32), chunks=(min(N, 1000), 10))
        f.create_dataset("state", data=st, chunks=(min(N, 1000), 4))
        f.create_dataset("proprio", data=st, chunks=(min(N, 1000), 4))
        f.create_dataset("episode_idx", data=np.repeat(np.arange(len(eps), dtype=np.int64), lens), chunks=(min(N, 1000),))
        f.create_dataset("step_idx", data=np.concatenate([np.arange(n, dtype=np.int64) for n in lens]),
                         chunks=(min(N, 1000),))
        f.create_dataset("ep_len", data=lens.astype(np.int32))
        f.create_dataset("ep_offset", data=np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64))
        f.create_dataset("teleport", data=np.concatenate([e["teleport"] for e in eps]), chunks=(min(N, 1000),))
        f.create_dataset("exit_idx", data=np.concatenate([e["exit_idx"] for e in eps]), chunks=(min(N, 1000),))
        f.create_dataset("trapped", data=((i == te.SEALED_IJ[0]) & (j == te.SEALED_IJ[1])).astype(np.uint8),
                         chunks=(min(N, 1000),))
        f.attrs["generator"] = "fmjepa/teleport_ft.py collect (teleport_env._collect_worker)"
        f.attrs["action_repeat"] = te.REPEAT
        f.attrs["env_steps_per_row"] = te.REPEAT
        f.attrs["render"] = json.dumps({"res": te.RES, "camera": "vpointmaze 'back' (agent-tracking)",
                                        "backend": "egl (llvmpipe)", "shadowsize": te.SHADOWSIZE})
        f.attrs["episodes"] = json.dumps([{k: e[k] for k in ("kind", "seed", "success", "decisions", "teleports",
                                                             "stuck_end", "trapped", "start_ij", "goal_ij")} for e in eps])
    os.replace(tmp, path)
    return N


def ep_stats(eps):
    out = {}
    for kind in ("policy", "explore"):
        es = [e for e in eps if e["kind"] == kind]
        if not es:
            continue
        blocked = 0
        for e in es:
            mv = np.linalg.norm(np.diff(e["qpos"][:, :2], axis=0), axis=1)
            want = np.linalg.norm(e["action2"][:-1], axis=1)
            blocked += int(((mv < 0.5 * want) & (e["teleport"][:-1] == 0)).sum())
        out[kind] = {"episodes": len(es), "rows": int(sum(len(e["qpos"]) for e in es)),
                     "decisions": int(sum(e["decisions"] for e in es)),
                     "success": float(np.mean([e["success"] for e in es])) if kind == "policy" else None,
                     "stuck_end": float(np.mean([e["stuck_end"] for e in es])),
                     "teleports": int(sum(e["teleports"] for e in es)),
                     "trapped_end": float(np.mean([e["trapped"] for e in es])), "blocked_decisions": blocked}
    return out


# ----------------------------------------------------------------------------- 1. collect
def collect(out):
    if SMOKE:  # read by the spawned workers when they import teleport_env
        os.environ["FT_POLICY_DEC"], os.environ["FT_EXPLORE_DEC"] = "12", "12"
    t0 = time.time()
    vec = te.VecEnv(WORKERS, SLOTS, target=te._collect_worker)  # spawned first; workers are torch-free
    data = LeWMTeleport(H, workers=0)
    wm = ac.load_wm(START, data, K_AC)  # the model the collector was trained in (same frozen encoder in every round)
    krr, probe, XY = fit_probe(wm, data, data._h5()["pixels"])
    pol = Pi0(wm, probe, XY, data)
    print(f"collector {COLLECTOR} (round {ROUND}, model {START})", flush=True)
    eps = [(0, SEED_POLICY + k, "policy") for k in range(N_POLICY)] + \
          [(0, SEED_EXPLORE + k, "explore") for k in range(N_EXPLORE)]
    res = vec.run(eps, pol)
    vec.close()
    val_ids = set(range(N_POLICY - N_VAL_POLICY, N_POLICY)) | \
        set(range(N_POLICY + N_EXPLORE - N_VAL_EXPLORE, N_POLICY + N_EXPLORE))
    tr = [e for k, e in enumerate(res) if k not in val_ids]
    va = [e for k, e in enumerate(res) if k in val_ids]
    n_tr = write_h5(DSETS / f"{DATA}_train.h5", tr)
    n_va = write_h5(DSETS / f"{DATA}_val.h5", va)
    summ = {"train": ep_stats(tr), "val": ep_stats(va), "rows": {"train": n_tr, "val": n_va},
            "files": [f"{DATA}_train.h5", f"{DATA}_val.h5"], "collect": te.COLLECT if not SMOKE else "smoke",
            "probe": {"c": krr.c, "alpha": krr.a}, "sec": time.time() - t0}
    (out / "collect.json").write_text(json.dumps(summ, indent=1))
    print(f"collected {len(res)} episodes in {time.time() - t0:.0f}s: train {n_tr} rows, val {n_va} rows | "
          f"{json.dumps(summ['train'])}", flush=True)


# ----------------------------------------------------------------------------- 2. finetune
def flow_terms(model, teacher, img, act, B, T):
    """lewm_fm.train_loss_shared for this configuration (plain encoder, direct sequence-flow predictor, pred_indep,
    x-prediction, logit-normal noise levels, diffusion forcing), with the SAME random draws in the same order, so with
    the same RNG state the per-row flow loss equals train_loss's (checked at step 0). Returns per-row flow loss (B*H,)
    and, if teacher is given, the per-row squared distance of the student's x-prediction to the teacher's (B*H,)."""
    D, H = model.D, model.H
    assert model.enc_kind == "det" and model.pred_direct and model.pred_indep and model.pred_loss == "x"
    assert not (model.flow_u or model.enc_sw or model.shortcut or model.separate_actions or model.epic or model.s0_frac)
    c, _ = model.enc_inputs(img)
    torch.randn(1, D, device=c.device, dtype=c.dtype)  # train_loss_shared's eta (unused for a plain encoder)
    torch.rand((), device=c.device)  # its shared s (unused for a plain encoder)
    u = c.view(B, T, D)
    hist = u[:, :H]
    tau = None
    if model.df:
        lo = model.df_tau_min
        tau = lo + (1 - lo) * torch.rand(B, H, device=c.device)
    hn = torch.randn_like(hist) if model.df else None
    hs = model.hist_in(hist, tau, hn) if model.df else hist
    pctx, pmask = lfm.hist_ctx(model.ctx_tokens(hs, act[:, :H]))
    cp = model.pred_cond(hs, act[:, :H]).reshape(B * H, D)
    tgt = u[:, 1:H + 1].reshape(B * H, D)
    sp = torch.rand(B * H, device=c.device)
    ep = torch.randn_like(tgt)
    if model.s_dist.startswith("logn"):
        sp = torch.sigmoid(torch.randn(B * H, device=c.device) + float(model.s_dist.split(":")[1]))
    xp = (1 - sp)[:, None] * ep + sp[:, None] * tgt.detach()
    uh = model.pred_flow(xp, sp, cp, pctx, pmask)
    flow = (uh.float() - tgt.float()).pow(2).mean(-1)
    if teacher is None:
        return flow, None
    with torch.no_grad():
        ht = teacher.hist_in(hist, tau, hn) if teacher.df else hist
        tctx, tmask = lfm.hist_ctx(teacher.ctx_tokens(ht, act[:, :H]))
        tc = teacher.pred_cond(ht, act[:, :H]).reshape(B * H, D)
        ut = teacher.pred_flow(xp, sp, tc, tctx, tmask)
    return flow, (uh.float() - ut.float()).pow(2).mean(-1)


def lewm_terms(model, teacher, img, act, B, T):
    """LeWM's own training loss (external/le-wm/train.py lejepa_forward: encode, predict from the first history_size = H
    latents and actions, MSE to the next latents; SIGReg only reaches the frozen encoder and is dropped), per row (B*H,),
    and the squared distance to the frozen teacher's prediction (B*H,) if teacher is given"""
    info = model.encode({"pixels": img.view(B, T, *img.shape[1:]), "action": act})
    emb, act_emb = info["emb"], info["act_emb"]
    pred = model.predict(emb[:, :H], act_emb[:, :H])
    tgt = emb[:, 1:]
    flow = (pred.float() - tgt.float()).pow(2).mean(-1).reshape(B * H)
    if teacher is None:
        return flow, None
    with torch.no_grad():
        tp = teacher.predict(emb[:, :H], teacher.action_encoder(act)[:, :H])
    return flow, (pred.float() - tp.float()).pow(2).mean(-1).reshape(B * H)


def build_model(spec, data):
    """the training copy of a world model -> (model, its args, its per-row loss function). LeWM: its own class, weights
    and stored BatchNorm statistics; flows: LeWMFM from the checkpoint, configured as lewm_fm.main"""
    if spec.startswith("lewm:"):
        lw = pe.LeWMOwn(spec.split(":", 1)[1])
        return lw.m, {"base_ckpt": lw.ckpt}, lewm_terms
    ck = torch.load(lfm.CKPT / f"{spec}.pt", map_location="cpu", weights_only=True)
    a = dict(ck["args"])
    model = lfm.LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=a["K_pred"], A=data.A,
                       head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False),
                       shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False),
                       flow_depth=a.get("flow_depth", 4), img=data.img, grad_ckpt=False).to(DEV)
    model.load_state_dict(ck["model"])
    configure(model, a)
    return model, a, flow_terms


def save_model(model, a, run):
    """a corrected world model under the name `run`, loadable by teleport_ac.load_wm (flows: $FMJEPA_CKPT/<run>.pt;
    LeWM: a checkpoint folder config.json + weights_epoch_10.pt that pe.LeWMOwn loads unchanged)"""
    sd = model.state_dict()
    if LEWM:
        d = LEWM_CKPTS / run
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text((LEWM_CKPTS / RUN0 / "config.json").read_text())
        (d / "finetune.json").write_text(json.dumps(a["finetune"], indent=1))
        dest = d / "weights_epoch_10.pt"
        torch.save(sd, dest)
    else:
        lfm.CKPT.mkdir(parents=True, exist_ok=True)
        dest = lfm.CKPT / f"{run}.pt"
        torch.save({"model": sd, "args": a}, dest)
    return dest


def finetune(out, variant):
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    data = LeWMTeleport(H)
    model, a, terms = build_model(START, data)
    params = trainable(model, variant)
    enc0 = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(("encoder.", "projector."))}
    n_tr = sum(p.numel() for p in params)
    parts = []
    for name in NEW_DATA:  # round 2: rounds 1 + 2 concatenated, windows drawn uniformly (Dreamer's uniform replay)
        p = StridedHDF5Dataset(f"{name}_train", frameskip=FS, num_steps=H + 1, keys_to_load=["pixels", "action"],
                               keys_to_cache=["action"])
        p.transform = ActionNorm(data.act_mean, data.act_std)  # the ORIGINAL data's action statistics
        parts.append(p)
    newds = parts[0] if len(parts) == 1 else torch.utils.data.ConcatDataset(parts)
    print(f"[{variant}] real data {NEW_DATA}: {[len(p) for p in parts]} windows; start model {START}", flush=True)
    dl = torch.utils.data.DataLoader(newds, batch_size=B_NEW, shuffle=True, drop_last=True, num_workers=2,
                                     persistent_workers=True, generator=torch.Generator().manual_seed(11))

    def new_batches():
        while True:
            for b in dl:
                yield b["pixels"], b["action"]
    it_new, it_old = new_batches(), data.loader(B_OLD)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, fused=True)
    wu = max(1, int(WARM * FT_STEPS))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / wu if i < wu else
                                            LR_END + (1 - LR_END) * 0.5 * (1 + math.cos(math.pi * (i - wu) / max(1, FT_STEPS - wu))))
    no_sigreg = lambda x: torch.zeros((), device=DEV)  # noqa: E731  (the encoder is frozen)
    teacher = None
    if DISTILL > 0:
        import copy
        teacher = copy.deepcopy(model).requires_grad_(False).eval()  # the start model (round 1: WM0, round 2: WM1), frozen
    model.train()
    model.encoder.eval()
    for m in model.modules():  # every BatchNorm keeps the base model's statistics, as at inference
        if isinstance(m, torch.nn.BatchNorm1d):
            m.eval()
    log = open(out / f"finetune_{variant}.jsonl", "w")
    print(f"[{variant}] fine-tuning {FT_NAME[variant]}: {n_tr / 1e6:.2f}M trainable parameters, {len(newds)} new windows, "
          f"{FT_STEPS} steps x ({B_OLD} original + {B_NEW} new) | setup {time.time() - t0:.0f}s", flush=True)
    T = H + 1
    t1 = time.time()
    for it in range(FT_STEPS):
        po, ao = next(it_old)
        pn, an = next(it_new)
        pix = torch.cat([po, pn])
        act = torch.cat([ao, an]).to(DEV, non_blocking=True)
        img = to_img(pix.flatten(0, 1), DEV, size=data.img)
        B = B_OLD + B_NEW
        if it == 0 and not LEWM:  # flow_terms must reproduce lewm_fm's training loss exactly (same draws, same RNG state)
            st = torch.cuda.get_rng_state()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, ref, _, _ = lfm.train_loss(model, img, act, no_sigreg, 0.0, B, T)
                torch.cuda.set_rng_state(st)
                mine, _ = flow_terms(model, None, img, act, B, T)
            torch.cuda.set_rng_state(st)
            print(f"[{variant}] loss check: lewm_fm {ref.item():.6f} vs flow_terms {mine.mean().item():.6f}", flush=True)
            assert abs(ref.item() - mine.mean().item()) <= 1e-4 * max(1.0, abs(ref.item())), "flow_terms != train_loss"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            flow, dist = terms(model, teacher, img, act, B, T)
            pred = flow.mean()
            loss = pred if dist is None else pred + DISTILL * dist[:B_OLD * H].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        if it % 100 == 0 or it == FT_STEPS - 1:
            rec = {"it": it, "pred": pred.item(), "pred_new": flow[B_OLD * H:].mean().item(),
                   "distill": None if dist is None else dist[:B_OLD * H].mean().item(), "gn": float(gn), "lr": sch.get_last_lr()[0],
                   "steps_per_s": (it + 1) / (time.time() - t1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if it % 1000 == 0 or it == FT_STEPS - 1:
                print(f"[{variant}] it {it} pred {rec['pred']:.4f} new {rec['pred_new']:.4f} distill {rec['distill']} "
                      f"gn {rec['gn']:.3f} lr {rec['lr']:.2e} "
                      f"{rec['steps_per_s']:.1f} it/s", flush=True)
    log.close()
    sd = model.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in enc0.items()), "encoder / projector changed"
    if "finetune" in a:  # round 2 starts from round 1's checkpoint: keep its record
        a["finetune_prev"] = a["finetune"]
    a.update({"name": FT_NAME[variant], "finetune": {
        "base": START, "round": ROUND, "variant": variant, "steps": FT_STEPS, "batch": [B_OLD, B_NEW], "lr": LR,
        "wd": WD, "warmup": WARM, "lr_end": LR_END, "new_data": [f"{n}_train" for n in NEW_DATA],
        "trainable_params": n_tr, "distill": DISTILL}})
    dest = save_model(model, a, FT_RUN[variant])
    print(f"[{variant}] saved {dest} in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- 3. gate
@torch.no_grad()
def roll(wm, probe, z0, A, n_s, T, seed):
    """z0 (W, H, D), A (W, T + H - 1, 10) normalised actions -> decoded positions (W, n_s, T, 2)"""
    W = len(z0)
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
    return np.stack(P, 1).reshape(W, n_s, T, 2).astype(np.float64)


def es(P, truth):
    t1 = np.linalg.norm(P - truth[:, None], axis=-1).mean(1)
    n = P.shape[1]
    t2 = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1).sum((1, 2)) / (n * (n - 1)) if n > 1 else 0.0
    return (t1 - 0.5 * t2).mean(0)  # (T,)


@torch.no_grad()
def imagined_success(wm, probe, pol, z0, goal):
    n = len(z0)
    zh = z0[:, None].repeat(1, H, 1)
    ah = pol.a_zero[None, None].repeat(n, H - 1, 1)
    p = probe(zh[:, -1])
    succ = torch.zeros(n, dtype=torch.bool, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    for _ in range(T_IMAG):
        a = pol.actor.mode(pol.feats(zh[:, -1], zh[:, -2], p, goal))
        act = torch.cat([ah, pol.act_in(a)[:, None]], 1)
        noise = torch.randn(n, H, zh.shape[-1], device=DEV, generator=g)
        with torch.autocast(**AMP):
            zn = wm.step(zh, act, noise).float()
        p = probe(zn)
        succ |= (p - goal).norm(dim=-1) <= ac.GOAL_R
        zh, ah = torch.cat([zh[:, 1:], zn[:, None]], 1), act[:, 1:]
    return float(succ.float().mean())


def gate(out, models=None, stem=None, note=None):
    """models = [(label, spec), ...] (mode measure): the same measurements for any models, no pass / winner; table
    <stem>, json OUT/<stem>.json"""
    measure = models is not None
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    jobs = [(t, s) for t in ac.TASKS for s in ac.seeds(t, N_IMAG, ac.SEED_FINAL)]
    frames, _, gxy, _ = te.render_starts(jobs)  # spawned process, software EGL
    data = LeWMTeleport(H, workers=0)
    vf = h5py.File(ac.val_file(data), "r")
    val = {k: vf[k][:] for k in ("state", "action", "teleport", "episode_idx")}
    v_px, tr_px = vf["pixels"], data._h5()["pixels"]
    held = f"pointmaze_teleport_ar5_ft{ASUF}" if measure else DATA  # measure: round 1's held-out pi0 episodes
    nf = h5py.File(DSETS / f"{held}_val.h5", "r")
    nval = {k: nf[k][:] for k in ("state", "action", "episode_idx")}
    n_px = nf["pixels"]
    mu, sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    wm0 = ac.load_wm(BASE, data, K_AC)
    krr, probe, XY = fit_probe(wm0, data, tr_px)
    pol = Pi0(wm0, probe, XY, data)
    # encoder / projector weights (not the BatchNorm buffers, which every model load recalibrates)
    enc_ref = {k: v.detach().clone() for k, v in wm0.m.named_parameters() if k.startswith(("encoder.", "projector."))}
    # windows (teleport_drift.py's rules and seeds)
    xy, ep = val["state"][:, :2].astype(np.float64), val["episode_idx"]
    hist_ok = np.flatnonzero((ep[:-2] == ep[2:]) & (np.linalg.norm(xy[1:-1] - xy[:-2], axis=1) <= 2.0)
                             & (np.linalg.norm(xy[2:] - xy[1:-1], axis=1) <= 2.0))
    hist_act = lambda r: (val["action"][r[:, None] + np.arange(H - 1)] - mu) / sd  # noqa: E731
    tile = lambda a2: (np.tile(np.clip(a2, -1, 1), (1, 1, 5)) - mu) / sd  # noqa: E731
    L = td.T_TRUE + H - 1
    full = hist_ok[hist_ok < len(ep) - L]
    full = full[ep[full] == ep[full + L]]
    rows = np.sort(np.random.default_rng(5).choice(full, td.N_WIN, replace=False))
    truth = xy[rows[:, None] + H + np.arange(td.T_TRUE)]
    last = xy[rows + H - 1]
    tj = (np.linalg.norm(truth - np.concatenate([last[:, None], truth[:, :-1]], 1), axis=-1) > 2.0).any(1)
    A_true = (val["action"][rows[:, None] + np.arange(td.T_TRUE + H - 1)] - mu) / sd
    u = td.make_env()
    maze = np.asarray(u.maze_map)
    lx = xy[hist_ok + H - 1]
    ci, cj = np.floor((lx[:, 1] + 6) / 4).astype(int), np.floor((lx[:, 0] + 6) / 4).astype(int)
    DIRS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    nb = np.stack([maze[ci, cj + 1], maze[ci, cj - 1], maze[ci + 1, cj], maze[ci - 1, cj]], 1) == 1
    tele_cell = np.zeros(len(ci), bool)
    for (ti, tj_) in te.TELE_IN_IJ:
        tele_cell |= (ci == ti) & (cj == tj_)
    cand = np.flatnonzero(nb.any(1) & ~tele_cell)
    pick = np.sort(np.random.default_rng(7).choice(cand, td.N_WIN, replace=False))
    rows_w = hist_ok[pick]
    d = np.array([DIRS[np.random.default_rng(int(r)).choice(np.flatnonzero(nb[p]))] for p, r in zip(pick, rows_w)])
    acts2 = np.repeat(d[:, None], td.T_WALL, 1)
    last_w = xy[rows_w + H - 1]
    Pw_true, tele_w = td.simulate(u, last_w, acts2, 10000 * td.SEED["wall"])
    keep = ~tele_w
    rows_w, d, last_w, Pw_true = rows_w[keep], d[keep], last_w[keep], Pw_true[keep]
    A_wall = np.concatenate([hist_act(rows_w), tile(acts2[keep])], 1)
    push_true = float(((Pw_true[:, -1] - last_w) * d).sum(-1).mean())
    nep = nval["episode_idx"]
    Ln = T_NEW + H - 1
    rows_n = np.flatnonzero(nep[:-Ln] == nep[Ln:]) if len(nep) > Ln else np.zeros(0, np.int64)
    nxy = nval["state"][:, :2].astype(np.float64)
    truth_n = nxy[rows_n[:, None] + H + np.arange(T_NEW)]
    A_new = np.nan_to_num((nval["action"][rows_n[:, None] + np.arange(T_NEW + H - 1)] - mu) / sd)
    z_true = pe.encode_rows(wm0, v_px, (rows[:, None] + np.arange(H)).reshape(-1)).float().view(len(rows), H, -1)
    z_wall = pe.encode_rows(wm0, v_px, (rows_w[:, None] + np.arange(H)).reshape(-1)).float().view(len(rows_w), H, -1)
    z_new = (pe.encode_rows(wm0, n_px, (rows_n[:, None] + np.arange(H)).reshape(-1)).float().view(len(rows_n), H, -1)
             if len(rows_n) else None)
    with torch.autocast(**AMP):
        z_img = wm0.encode(to_img(torch.from_numpy(frames).to(DEV).permute(0, 3, 1, 2), DEV, size=112)).float()
    g_img = torch.from_numpy(gxy).float().to(DEV)
    wins = pe.jump_windows(val)
    if SMOKE:
        wins = wins[:64]
    print(f"gate sets: wall {len(rows_w)} windows (true push {push_true:.2f}), recorded {len(rows)} ({int((~tj).sum())} "
          f"without teleport), held-out new {len(rows_n)} windows x {T_NEW}, jump windows {len(wins)}, pi0 starts "
          f"{len(jobs)} | {time.time() - t0:.0f}s", flush=True)
    res = {}
    if not measure:
        models = [("WM0", BASE)] + ([("WM1", R1_SPEC)] if ROUND == 2 else []) + [(v, FT_NAME[v]) for v in VARIANTS]
    for lab, name in models:
        t1 = time.time()
        wm = wm0 if lab == "WM0" else ac.load_wm(name, data, K_AC)
        params = dict(wm.m.named_parameters())
        same = all(torch.equal(params[k], v) for k, v in enc_ref.items())
        b = pe.branching(wm, krr, v_px, val, wins, mu, sd, "unmasked")
        Pw = roll(wm, probe, z_wall, A_wall, M_S, td.T_WALL, 24)
        push = float(((Pw[:, :, -1] - last_w[:, None]) * d[:, None]).sum(-1).mean())
        Pt = roll(wm, probe, z_true[~tj], A_true[~tj], M_S, td.T_TRUE, 21)
        es_true = es(Pt, truth[~tj])
        es_new = es(roll(wm, probe, z_new, A_new, M_S, T_NEW, 31), truth_n) if len(rows_n) else np.full(T_NEW, np.nan)
        imag = imagined_success(wm, probe, pol, z_img, g_img)
        res[lab] = {"spec": name, "encoder_identical": same, "wall_push_h": push, "wall_push_true": push_true,
                    "valid": b["valid"], "exit_share_tv": b["exit_share_tv"], "jump_es_over_mean_copy": b["es_over_mean_copy"],
                    "exit_share_of_valid": b["exit_share_of_valid"], "true_exit_share": b["true_exit_share"],
                    "es_true_h1": float(es_true[0]), "es_true_hT": float(es_true[-1]),
                    "es_new_mean": float(np.mean(es_new)), "es_new_curve": es_new.tolist(), f"{CLAB}_imagined_success": imag}
        print(f"[{lab}] encoder identical {same} | wall push h{td.T_WALL} {push:.2f} (true {push_true:.2f}) | valid "
              f"{b['valid']:.3f} TV {b['exit_share_tv']} jump ES/copy {b['es_over_mean_copy']:.3f} | recorded ES h1 "
              f"{es_true[0]:.3f} h{td.T_TRUE} {es_true[-1]:.3f} | held-out new ES mean {np.mean(es_new):.3f} | {CLAB} "
              f"imagined {imag:.2f} | {time.time() - t1:.0f}s", flush=True)
        if lab != "WM0":
            del wm
            torch.cuda.empty_cache()
    if measure:
        tab = out / "tables" if SMOKE else REPO / "v2/paper_data/teleport"
        tab.mkdir(parents=True, exist_ok=True)
        (out / f"{stem}.json").write_text(json.dumps({"results": res, "K": K_AC, "samples": M_S}, indent=1))
        ac.write_table([{"model": lab, "spec": r["spec"], f"wall push h{td.T_WALL}": r["wall_push_h"],
                         "wall push true": r["wall_push_true"], "valid": r["valid"], "exit-share TV": r["exit_share_tv"],
                         "recorded ES h1": r["es_true_h1"], f"recorded ES h{td.T_TRUE}": r["es_true_hT"],
                         "held-out new ES": r["es_new_mean"], f"{CLAB} imagined success": r[f"{CLAB}_imagined_success"]}
                        for lab, r in res.items()], tab / stem, note or "")
        print((tab / f"{stem}.md").read_text(), flush=True)
        print(f"measure: {stem} | {time.time() - t0:.0f}s", flush=True)
        return
    base = res["WM0"]
    for v in [m for m, _ in models if m != "WM0"]:
        r = res[v]
        tv_ok = base["exit_share_tv"] is None or (  # WM0 without valid exit predictions (LeWM): nothing to preserve
            r["exit_share_tv"] is not None and r["exit_share_tv"] <= base["exit_share_tv"] + TV_RISE)
        r["pass"] = bool(r["encoder_identical"] and r["wall_push_h"] < WALL_MAX and r["valid"] >= base["valid"] - VALID_DROP
                         and tv_ok)
    ok = [v for v in VARIANTS[::-1] if res[v]["pass"]]  # B first: ties go to B
    winner = min(ok, key=lambda v: res[v]["es_new_mean"]) if ok else None
    if SMOKE and winner is None:
        winner = "A"
        print("smoke: gate not enforced, using A", flush=True)
    rule = (f"PASS = wall push at step {td.T_WALL} < {WALL_MAX} and valid >= WM0 - {VALID_DROP} and exit-share TV <= WM0 + "
            f"{TV_RISE} (encoder unchanged); winner = passing variant with the lower held-out new-episode ES (mean over "
            f"{T_NEW} steps), tie -> B")
    if ROUND == 2:  # Dreamer-style round: measured, not enforced (rule fixed in the module docstring)
        rule = "round 2 (Dreamer-style): " + rule.replace("PASS =", "pass (measured, not enforced) =") + \
            "; WM2 = variant A is used whatever the result"
        winner = "A"
    (out / "gate.json").write_text(json.dumps({"rule": rule, "winner": winner, "results": res, "K": K_AC,
                                               "samples": M_S}, indent=1))
    tab = out / "tables" if SMOKE else REPO / "v2/paper_data/teleport"
    tab.mkdir(parents=True, exist_ok=True)
    rows_t = [{"model": lab, "spec": r["spec"], "pass": r.get("pass"), f"wall push h{td.T_WALL}": r["wall_push_h"],
               "wall push true": r["wall_push_true"], "valid": r["valid"], "exit-share TV": r["exit_share_tv"],
               "jump ES/mean copy": r["jump_es_over_mean_copy"], "recorded ES h1": r["es_true_h1"],
               f"recorded ES h{td.T_TRUE}": r["es_true_hT"], "held-out new ES": r["es_new_mean"],
               f"{CLAB} imagined success": r[f"{CLAB}_imagined_success"]} for lab, r in res.items()]
    arm_label = {"df": "DF seq-flow", "seqflow": "Seq-flow", "lewm": "LeWM"}[ARM]
    what = ("wall-correction round 1" if ROUND == 1 else
            f"wall-correction round 2 (Dreamer-style: collected with pi1, WM1 {R1_SPEC} -> WM2, real data of rounds 1 + 2)")
    ac.write_table(rows_t, tab / f"ft_gate{'_distill' if DISTILL > 0 else ''}{RTAG}{STEM}", f"{arm_label} {what} (fmjepa/teleport_ft.py{', distillation anchor beta = ' + str(DISTILL) if DISTILL > 0 else ''}), checks after fine-tuning, "
                   f"K = {K_AC}. {rule}. Winner: {winner}.")
    print(f"gate: winner {winner} | {time.time() - t0:.0f}s", flush=True)
    if winner is None:
        print("GATE FAILED: no variant passed; no actor-critic", flush=True)
        sys.exit(3)
    (out / "winner.txt").write_text(FT_NAME[winner] + "\n")


# ----------------------------------------------------------------------------- 5. report
def report(out, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, curves = [], {}
    online = os.environ.get("FT_REPORT") == "online"  # the Dreamer-style online run (fmjepa/teleport_online.py)
    pols = ([("pi0 (WM0)", PI0_DIR), ("pi1 (WM1)", PI1_DIR), ("online", run_dir)] if online else
            [("pi0 (WM0)", PI0_DIR), ("pi1 (WM1)", run_dir)] if ROUND == 1 else
            [("pi0 (WM0)", PI0_DIR), ("pi1 (WM1)", PI1_DIR), ("pi2 (WM2)", run_dir)])
    for lab, d in pols:
        curves[lab] = []
        for upd in UPDS:
            p = d / f"eval_{upd}.json"
            if not p.exists():
                continue
            e = json.loads(p.read_text())
            r = e["real"]
            rows.append({"policy": lab, "updates": upd, "episodes": r["n"], "real success": r["success"],
                         "ci lo": r["success_ci"][0], "ci hi": r["success_ci"][1], "teleport": r["teleport_rate"],
                         "trapped": r["trapped_rate"], "imagined success": e["imagined"]["success"],
                         "per task": "/".join(f"{r['per_task'][str(t)]['success']:.2f}" for t in ac.TASKS)})
            curves[lab].append((upd, r["success"], e["imagined"]["success"], r["teleport_rate"]))
    tab = out / "tables" if SMOKE else REPO / "v2/paper_data/teleport"
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    tab.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    arm_label = {"df": "DF seq-flow", "seqflow": "Seq-flow", "lewm": "LeWM"}[ARM]
    stem = f"ft_ac{'_distill' if DISTILL > 0 else ''}{RTAG}{STEM}"
    if online:
        stem = f"ft_ac_online{STEM}"
        note = (f"{arm_label} actor-critic: pi0 in the offline WM0; pi1 after one big-batch round (150 real episodes "
                f"collected by pi0, then 4,000 model updates, then a new policy from scratch in WM1"
                f"{', which missed the gate: user decision' if LEWM else ''}); online = Dreamer-style from WM0 + pi0: one "
                f"model update and one policy update per step, 5 real episodes with the current policy every 500 steps "
                f"(150 in all), x-axis = online updates")
    elif ROUND == 1:
        g = json.loads((out / "gate.json").read_text()) if (out / "gate.json").exists() else {}
        wm1 = ("winner of ft_gate" if g.get("winner") or SMOKE else
               f"variant {run_dir.name[-1]}, which did NOT pass ft_gate; trained anyway by the user's decision, a "
               f"recorded deviation from the pre-set rule")
        note = (f"{arm_label} actor-critic before (pi0, offline WM0) and after one round of real-data correction (pi1, "
                f"WM1 = {wm1}), same recipe and seeds")
    else:
        dev = (" (LeWM's WM1 did not pass round 1's gate; used by the user's decision)" if LEWM else "")
        note = (f"{arm_label} actor-critic after 0, 1 and 2 rounds of Dreamer-style real-data correction: pi0 in the "
                f"offline WM0, pi1 in WM1{dev}, pi2 in WM2 = WM1 corrected again with pi1's episodes + exploration "
                f"(real data of rounds 1 + 2), each trained from scratch with the same recipe and seeds")
    ac.write_table(rows, tab / stem, note + "; real checks on "
                   "OGBench's 5 tasks (40 episodes per task mid-training, 100 at 15,000), imagined = same policy inside "
                   "its own model.")
    td.style()
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.7))
    # one hue, light -> dark with the round (an ordered quantity), line style as a second cue
    sty = {"pi0 (WM0)": ("#3DB585", ":"), "pi1 (WM1)": ("#0E7A52", "--"), "pi2 (WM2)": ("#063D29", "-")}
    if online:
        sty = {"pi0 (WM0)": ("#3DB585", ":"), "pi1 (WM1)": ("#0E7A52", "--"), "online": ("#063D29", "-")}
    elif ROUND == 1:
        sty = {"pi0 (WM0)": ("#1BAF7A", "--"), "pi1 (WM1)": ("#0E7A52", "-")}
    for lab, (col, ls) in sty.items():
        c = np.array(curves.get(lab) or [[np.nan] * 4])
        for a, k in zip(ax, (1, 2, 3)):
            a.plot(c[:, 0], c[:, k], color=col, ls=ls, marker="o", ms=3, label=lab)
    for a, t in zip(ax, ("real success", "imagined success (own model)", "episodes entering a teleporter")):
        a.set_title(t)
        a.set_xlabel("actor-critic updates")
        a.set_ylim(-0.02, 1.02)
    ax[0].legend(loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"{stem}.{ext}")
    plt.close(fig)
    print((tab / f"{stem}.md").read_text(), flush=True)


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    if mode == "collect":
        collect(out)
    elif mode == "finetune":
        finetune(out, sys.argv[3])
    elif mode == "gate":
        gate(out)
    elif mode == "measure":  # measure OUT STEM LABEL=SPEC ... (notes from FT_MEASURE_NOTE)
        gate(out, [tuple(x.split("=", 1)) for x in sys.argv[4:]], sys.argv[3], os.environ.get("FT_MEASURE_NOTE"))
    elif mode == "report":
        report(out, Path(sys.argv[3]))
    else:
        raise SystemExit(f"unknown mode {mode}")
