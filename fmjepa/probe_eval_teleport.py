"""Teleport lambda screen: RBF position probes and branching metrics for LeWM (its own train.py) and seq-flow runs.

Data: pointmaze_teleport_{train,val}.h5 (fmjepa/render_teleport_h5.py; 64 px frames, resized to 112 px as in training).
  * position probe: RBF kernel ridge from frozen latents to agent (x, y), fit on N_FIT frames from LeWM's training
    windows of the TRAIN file, tested on the VAL file: ORDINARY frames (N_TEST rows not right after a jump) and ALL
    LANDING frames (the frame right after a jump). Bandwidth (c x median sq. distance) and ridge alpha chosen on an inner
    80/20 split of the fitting frames.
  * score (fixed before results): mean of position R^2 on ordinary and on landing frames. Pick the best lambda per arm.
  * branching, on VAL jump windows (3 history frames, the predicted step crosses the jump): seq-flow draws M samples
    with K Euler steps, LeWM gives its single prediction; each prediction is decoded by that model's probe. valid =
    fraction within VALID_R units of one of the 3 exits; coverage = distinct exits hit per window; energy score of the
    decoded positions against the true landing, divided by the copy baseline (distance from the last observed position
    to the landing). Reported with three settings of the 2 post-jump actions of the conditioning block (the last block
    of 5 actions spans the jump): "marginal" (PRIMARY since 2026-12-07): taken from a random other jump window, a
    different donor for each sample (and for each of LeWM's M predictions), i.e. future actions unknown; "masked": set
    to 0 (the original primary; job jaya showed 0 reads as a (1,7) landing, because after landing at (6,1)/(6,10) the
    agent heads in -y while at (1,7) the mean action is ~0); "unmasked": the window's true actions (they reveal part of
    the outcome).
  * WINDOWS=train (diagnostic, added after the 10-epoch lambda-0.02 models stopped branching): the same branching
    metrics on jump windows of the TRAIN file that are in LeWM's training split (windows the models trained on; at
    most N_TRWIN of them, fixed seed). Collapse on these too = the flow head lost modes; branching on these but not on
    VAL = over-fitting the training teleports. Probes are unchanged (fit on TRAIN frames, R^2 on VAL frames).
usage: probe_eval_teleport.py OUT_DIR MODEL [MODEL ...]
  MODEL = a lewm_fm run name (checkpoint in $FMJEPA_CKPT) or lewm:<run> (LeWM checkpoint folder
  $STABLEWM_HOME/checkpoints/<run>/ written by le-wm's SaveCkptCallback; the last weights_epoch_*.pt is used, or
  weights_epoch_<E>.pt for lewm:<run>@<E>). Results go to OUT_DIR/<run>.json (<run>_ep<E>.json for @<E>).
  env: N_FIT (8000) N_TEST (4000) M (16) K (16) WINDOWS (val | train) N_TRWIN (1024)
  Decision-rate data (2026-12-07; FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train, run names TA5_*): one
  row = one held decision (5 env steps), so a model step is one row; jump windows = the predicted step (row r+2 -> r+3)
  contains a jump, no jump in the history; every action in a block was chosen before the jump, so only the true actions
  are evaluated ("unmasked", primary). Also reported for every protocol (added 2026-12-07; ES/copy's per-window
  normaliser depends on where the agent landed, which makes it improper): es_mean (energy score in maze units, averaged
  over windows), copy_mean, es_over_mean_copy = es_mean / copy_mean, and exit_share_tv = total-variation distance
  between the shares of valid samples per exit and the true exit shares of the windows.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from lewm_fm import CKPT, LeWMFM, recalib_bn  # noqa: E402
from lewm_data import FS  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from train import to_img  # noqa: E402

DEV = "cuda"
N_FIT, N_TEST, M, K = (int(os.environ.get(k, d)) for k, d in (("N_FIT", 8000), ("N_TEST", 4000), ("M", 16), ("K", 16)))
WINDOWS, N_TRWIN = os.environ.get("WINDOWS", "val"), int(os.environ.get("N_TRWIN", 1024))
assert WINDOWS in ("val", "train"), WINDOWS
H = 3
AR5 = FS == 1  # decision-rate data: one row per model step
JUMP_OFF = 0 if AR5 else 2  # row of the jump inside the last block: 0 (one row per block) or r+12 for frameskip-5 rows
MODES = ("unmasked",) if AR5 else ("marginal", "masked", "unmasked")
EXIT_XY = np.array([[24.0, 0.0], [0.0, 20.0], [36.0, 20.0]])  # (1,7) sealed, (6,1), (6,10)
VALID_R = 2.0
C_GRID, A_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0), (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
AMP = dict(device_type="cuda", dtype=torch.bfloat16)


def _r2(P, Y):
    return float((1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)).mean())


class KRR:
    def fit(self, X, Y, rng):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xs = (X - self.mu) / self.sd
        self.ymu, self.ysd = Y.mean(0), Y.std(0) + 1e-9
        Ys = (Y - self.ymu) / self.ysd
        n = len(Xs)
        sub = Xs[torch.from_numpy(rng.choice(n, min(n, 2000), replace=False)).to(Xs.device)]
        self.med = torch.cdist(sub, sub).pow(2).median().clamp_min(1e-6)
        perm = torch.from_numpy(rng.permutation(n)).to(Xs.device)
        tr, va = perm[: int(0.8 * n)], perm[int(0.8 * n):]
        best = None
        for c in C_GRID:
            Ktr, Kva = self._k(Xs[tr], Xs[tr], c), self._k(Xs[va], Xs[tr], c)
            for a in A_GRID:
                W = torch.linalg.solve(Ktr + a * torch.eye(len(tr), device=Xs.device, dtype=Ktr.dtype), Ys[tr])
                r2 = _r2(Kva @ W, Ys[va])
                if best is None or r2 > best[0]:
                    best = (r2, c, a)
        self.c, self.a = best[1:]
        self.Xs = Xs
        self.W = torch.linalg.solve(self._k(Xs, Xs, self.c) + self.a * torch.eye(n, device=Xs.device, dtype=Xs.dtype), Ys)
        return self

    def _k(self, A, B, c):
        return torch.exp(-torch.cdist(A, B).pow(2) / (c * self.med))

    def predict(self, X):
        return (self._k((X - self.mu) / self.sd, self.Xs, self.c) @ self.W) * self.ysd + self.ymu


class LeWMOwn:
    """A LeWM trained by external/le-wm/train.py, loaded into stable-worldmodel's LeWM class (same parameter names;
    the targets are remapped so the repo's old jepa.py / module.py are never imported)."""
    stochastic = False
    REMAP = {"jepa.JEPA": "stable_worldmodel.wm.lewm.LeWM", "module.ARPredictor": "stable_worldmodel.wm.lewm.module.Predictor",
             "module.Embedder": "stable_worldmodel.wm.lewm.module.Embedder", "module.MLP": "stable_worldmodel.wm.lewm.module.MLP"}

    def __init__(self, run):
        import hydra
        run, _, epoch = run.partition("@")
        d = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / run
        w = d / f"weights_epoch_{epoch}.pt" if epoch else \
            max(d.glob("weights_epoch_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
        cfg = json.loads(json.dumps(json.load(open(d / "config.json"))), object_hook=self._remap)
        self.m = hydra.utils.instantiate(cfg)
        self.m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=True)
        self.m = self.m.to(DEV).eval()
        self.ckpt = str(w)

    @classmethod
    def _remap(cls, o):
        if "_target_" in o:
            o["_target_"] = cls.REMAP.get(o["_target_"], o["_target_"])
        return o

    def encode(self, img):
        return self.m.encode({"pixels": img[:, None]})["emb"][:, 0]

    def step(self, emb, act, noise):
        return self.m.predict(emb, self.m.action_encoder(act))[:, -1]


class Ours:
    stochastic = True

    def __init__(self, name, data):
        ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
        a = ck["args"]
        m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=K, A=data.A, head=a.get("flow_head", "mlp"),
                   share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False),
                   pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4), img=data.img,
                   grad_ckpt=False)
        m.load_state_dict(ck["model"])
        m.tau_ctx = a.get("tau_ctx", 1.0)
        recalib_bn(m.to(DEV), data, DEV)
        self.m = m.eval()
        self.ckpt = str(CKPT / f"{name}.pt")

    def encode(self, img):
        return self.m.encode(img)

    def step(self, emb, act, noise):
        return self.m.predict(emb, act, noise)[:, -1]


@torch.no_grad()
def encode_rows(model, px, rows, bs=512):
    out = []
    for i in range(0, len(rows), bs):
        fr = torch.from_numpy(np.stack([px[int(r)] for r in rows[i:i + bs]])).permute(0, 3, 1, 2)
        with torch.autocast(**AMP):
            out.append(model.encode(to_img(fr, DEV, size=112)).double())
    return torch.cat(out)


def jump_windows(val):
    """Start rows r of VAL (or TRAIN) windows whose last history frame is r+2FS and whose predicted frame r+3FS lies after
    a jump at row tj = r+2FS+JUMP_OFF (jump between tj and tj+1: r+12 for frameskip-5 rows, r+2 for one row per
    decision); the history rows contain no other jump."""
    tele, ep = val["teleport"], val["episode_idx"]
    out = []
    for tj in np.flatnonzero(tele):
        r = tj - 2 * FS - JUMP_OFF
        if r < 0 or r + 3 * FS >= len(ep) or ep[r] != ep[r + 3 * FS] or tele[r:r + 2 * FS].any():
            continue
        out.append(r)
    return np.array(out, dtype=np.int64)


@torch.no_grad()
def branching(model, probe, px, val, wins, act_mu, act_sd, mode):
    assert mode in MODES, mode
    xy = val["state"][:, :2]
    hist_rows = wins[:, None] + FS * np.arange(H)[None]
    arows = wins[:, None, None] + FS * np.arange(H)[None, :, None] + np.arange(FS)[None, None]
    act_np = (val["action"][arows] - act_mu) / act_sd  # (W, H, FS, 2)
    if mode == "masked":  # post-jump actions of the last block (rows after tj = r+12) -> 0 (their normalised mean)
        act_np[:, -1, 3:] = 0.0
    to_t = lambda a: torch.from_numpy(a.reshape(len(wins), H, FS * a.shape[-1]).astype(np.float32)).to(DEV)  # noqa: E731
    act = to_t(act_np)
    emb = encode_rows(model, px, hist_rows.reshape(-1)).float().view(len(wins), H, -1)
    marg = mode == "marginal"
    n_s = M if (model.stochastic or marg) else 1
    g = torch.Generator(device=DEV).manual_seed(5)
    donors = np.random.default_rng(6).integers(0, len(wins), size=(n_s, len(wins))) if marg else None
    preds = []
    for i in range(n_s):
        a = act
        if marg:  # post-jump actions from another jump window (a different donor per sample)
            am = act_np.copy()
            am[:, -1, 3:] = act_np[donors[i], -1, 3:]
            a = to_t(am)
        noise = torch.randn(len(wins), H, emb.shape[-1], device=DEV, generator=g)
        with torch.autocast(**AMP):
            preds.append(model.step(emb, a, noise).double())
    P = torch.stack(preds, 1)  # (W, S, D)
    dec = probe.predict(P.flatten(0, 1)).view(len(wins), n_s, 2).cpu().numpy()
    y = xy[wins + 3 * FS]
    last = xy[wins + 2 * FS]
    d_ex = np.linalg.norm(dec[:, :, None] - EXIT_XY[None, None], axis=-1)  # (W, S, 3)
    hit = np.where(d_ex.min(-1) <= VALID_R, d_ex.argmin(-1), -1)
    cover = np.array([len(set(h[h >= 0])) for h in hit])
    t1 = np.linalg.norm(dec - y[:, None], axis=-1).mean(1)
    t2 = (np.linalg.norm(dec[:, :, None] - dec[:, None], axis=-1).sum((1, 2)) / (n_s * (n_s - 1))) if n_s > 1 else 0.0
    copy = np.linalg.norm(last - y, axis=-1)
    es_w = t1 - 0.5 * t2  # per-window energy score, maze units
    es = es_w / copy
    v = hit[hit >= 0]
    shares = [float((v == e).mean()) if len(v) else 0.0 for e in range(3)]
    true_ex = np.linalg.norm(y[:, None] - EXIT_XY[None], axis=-1).argmin(1)
    true_sh = np.bincount(true_ex, minlength=3) / len(true_ex)
    return {"windows": int(len(wins)), "samples_per_window": n_s, "valid": float((hit >= 0).mean()),
            "coverage_mean": float(cover.mean()), "windows_2plus_exits": float((cover >= 2).mean()),
            "es_ratio": float(np.mean(es)), "exit_share_of_valid": shares,
            "es_mean": float(es_w.mean()), "copy_mean": float(copy.mean()),
            "es_over_mean_copy": float(es_w.mean() / copy.mean()),
            "exit_share_tv": float(0.5 * np.abs(np.array(shares) - true_sh).sum()) if len(v) else None,
            "true_exit_share": true_sh.tolist()}


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    data = LeWMTeleport(H, workers=0)
    tname = Path(data.ds.h5_path).name
    vpath = Path(data.ds.h5_path).with_name(tname.replace("_train", "_val"))
    assert AR5 == ("_ar5_" in tname), f"FMJEPA_FS={FS} does not match the data file {tname}"
    for spec in sys.argv[2:]:  # checkpoints trained on the decision-rate data are named TA5_*
        assert ("TA5_" in spec) == AR5, f"{spec} vs data {tname}: set FMJEPA_FS / FMJEPA_TELEPORT_DATA to the run's data"
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    vf = h5py.File(vpath, "r")
    val = {k: vf[k][:] for k in ("state", "action", "teleport", "episode_idx")}
    rng = np.random.default_rng(0)
    fit_rows = np.sort(rng.choice(data.train_starts, N_FIT, replace=False))
    ep = val["episode_idx"]
    landing = np.flatnonzero(val["teleport"][:-1]) + 1
    landing = landing[ep[landing] == ep[landing - 1]]
    ordinary_pool = np.setdiff1d(np.arange(len(ep)), landing)
    test_rows = np.sort(rng.choice(ordinary_pool, N_TEST, replace=False))
    tr_px, v_px = data._h5()["pixels"], vf["pixels"]
    if WINDOWS == "train":  # branching on windows the models trained on (see the docstring)
        with h5py.File(data.ds.h5_path, "r") as f:
            bsrc = {k: f[k][:] for k in ("state", "action", "teleport", "episode_idx")}
        wins = np.intersect1d(jump_windows(bsrc), data.train_starts)
        if len(wins) > N_TRWIN:
            wins = np.sort(np.random.default_rng(2).choice(wins, N_TRWIN, replace=False))
        b_px = tr_px
    else:
        bsrc, wins, b_px = val, jump_windows(val), v_px
    act_mu, act_sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    true_exit = np.linalg.norm(bsrc["state"][wins + 3 * FS, None, :2] - EXIT_XY[None], axis=-1).argmin(1)
    print(f"fit {len(fit_rows)} train frames | test {len(test_rows)} ordinary + {len(landing)} landing VAL frames | "
          f"{len(wins)} {WINDOWS.upper()} jump windows (true exits {np.bincount(true_exit, minlength=3).tolist()})",
          flush=True)
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    Yord = torch.from_numpy(val["state"][test_rows, :2].astype(np.float64)).to(DEV)
    Ylan = torch.from_numpy(val["state"][landing, :2].astype(np.float64)).to(DEV)
    for spec in sys.argv[2:]:
        t0 = time.time()
        model = LeWMOwn(spec.split(":", 1)[1]) if spec.startswith("lewm:") else Ours(spec, data)
        probe = KRR().fit(encode_rows(model, tr_px, fit_rows), Yfit, np.random.default_rng(1))
        Pord, Plan = probe.predict(encode_rows(model, v_px, test_rows)), probe.predict(encode_rows(model, v_px, landing))
        arm = "LeWM" if spec.startswith("lewm:") else "DF seq-flow" if "dfseqflow" in spec else "seq-flow"
        res = {"model": spec, "checkpoint": model.ckpt, "arm": arm,
               "lambda": float(re.findall(r"lam([0-9.]+)", spec)[-1].rstrip(".")),
               "probe": {"c": probe.c, "alpha": probe.a},
               "r2_ordinary": _r2(Pord, Yord), "err_ordinary": float((Pord - Yord).norm(dim=1).mean()),
               "r2_landing": _r2(Plan, Ylan), "err_landing": float((Plan - Ylan).norm(dim=1).mean()),
               "n_ordinary": int(len(test_rows)), "n_landing": int(len(landing))}
        res["score"] = 0.5 * (res["r2_ordinary"] + res["r2_landing"])
        res["branching"] = {m: branching(model, probe, b_px, bsrc, wins, act_mu, act_sd, m) for m in MODES}
        res["branching_primary"] = MODES[0]
        res["data_file"] = tname
        res["windows_from"] = WINDOWS
        res["true_exit_counts"] = np.bincount(true_exit, minlength=3).tolist()
        res["sec"] = time.time() - t0
        name = spec.replace("lewm:", "").replace("@", "_ep")
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
        b = res["branching"][MODES[0]]
        extra = "" if AR5 else (f" | masked: valid {res['branching']['masked']['valid']:.2f} 2+ "
                                f"{res['branching']['masked']['windows_2plus_exits']:.2f}")
        print(f"{spec:26s} score {res['score']:.3f} | R2 ord {res['r2_ordinary']:.3f} land {res['r2_landing']:.3f} | "
              f"err ord {res['err_ordinary']:.2f} land {res['err_landing']:.2f} | {MODES[0]}: valid {b['valid']:.2f} "
              f"cover {b['coverage_mean']:.2f} 2+ {b['windows_2plus_exits']:.2f} ES/meancopy {b['es_over_mean_copy']:.3f} "
              f"(ES/copy {b['es_ratio']:.3f}) share {[round(v, 2) for v in b['exit_share_of_valid']]} TV "
              f"{b['exit_share_tv'] if b['exit_share_tv'] is None else round(b['exit_share_tv'], 3)}{extra} | "
              f"{res['sec']:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
