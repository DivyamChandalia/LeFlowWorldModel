"""RBF kernel-ridge probes of Push-T state from frozen world-model latents (LeWM data, 224 px).

For every model, on the SAME frames:
  * encoder probes: fit on N_FIT frames from LeWM's training windows, test on N_TEST frames from its validation
    windows (lewm_data.LeWMPushT: LeWM's own 90/10 split). Targets: agent position, block position, block angle
    (sin, cos), agent velocity.
  * rollout probes: 3 real history frames, then 5 model steps with the dataset's actions (K = 1 for flow models);
    the probe fitted on real latents decodes each predicted latent, compared with the simulator state of that frame.
Probe: kernel ridge with an RBF kernel on standardised latents; bandwidth = c * median pairwise squared distance and
ridge alpha chosen per target group on an inner 80/20 split of the fitting frames, then refit on all of them.

Selection score for lambda (fixed before results): mean test R^2 over agent position, block position and block angle
on real-frame latents. Velocity is reported but not scored (one still frame cannot show it). Tie-break: rollout block
position error at h = 5.

usage: probe_eval.py OUT_DIR MODEL [MODEL ...]
  MODEL = a lewm_fm run name (checkpoint in $FMJEPA_CKPT) or "official" (LeWM, $STABLEWM_HOME/checkpoints/hf_pusht)
  env: N_FIT (8000) N_TEST (4000) N_ROLL (1000) DEV (cuda)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from lewm_fm import CKPT, LeWMFM, recalib_bn  # noqa: E402
from lewm_data import FS, LeWMPushT  # noqa: E402
from train import to_img  # noqa: E402

DEV = os.environ.get("DEV", "cuda")
N_FIT, N_TEST, N_ROLL = (int(os.environ.get(k, d)) for k, d in (("N_FIT", 8000), ("N_TEST", 4000), ("N_ROLL", 1000)))
H, R = 3, 5  # history frames, rollout steps
GROUPS = {"agent_pos": [0, 1], "block_pos": [2, 3], "angle": [4, 5], "agent_vel": [6, 7]}
SCORED = ("agent_pos", "block_pos", "angle")
C_GRID, A_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0), (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def targets(raw):  # raw state (N, 7): agent xy, block xy, block angle, agent velocity -> (N, 8)
    return np.concatenate([raw[:, :4], np.sin(raw[:, 4:5]), np.cos(raw[:, 4:5]), raw[:, 5:7]], 1).astype(np.float64)


class KRR:
    """RBF kernel ridge on standardised inputs; c and alpha chosen on an inner split per target group."""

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
        self.params = {}
        for g, cols in GROUPS.items():
            best = None
            for c in C_GRID:
                Ktr = self._k(Xs[tr], Xs[tr], c)
                Kva = self._k(Xs[va], Xs[tr], c)
                for a in A_GRID:
                    W = torch.linalg.solve(Ktr + a * torch.eye(len(tr), device=Xs.device, dtype=Ktr.dtype), Ys[tr][:, cols])
                    r2 = _r2(Kva @ W, Ys[va][:, cols])
                    if best is None or r2 > best[0]:
                        best = (r2, c, a)
            self.params[g] = best[1:]
        self.Xs = Xs
        self.W = {}
        for g, cols in GROUPS.items():
            c, a = self.params[g]
            K = self._k(Xs, Xs, c)
            self.W[g] = torch.linalg.solve(K + a * torch.eye(n, device=Xs.device, dtype=K.dtype), Ys[:, cols])
        return self

    def _k(self, A, B, c):
        return torch.exp(-torch.cdist(A, B).pow(2) / (c * self.med))

    def predict(self, X):
        Xs = (X - self.mu) / self.sd
        out = torch.zeros(len(X), 8, device=X.device, dtype=torch.float64)
        for g, cols in GROUPS.items():
            out[:, cols] = self._k(Xs, self.Xs, self.params[g][0]) @ self.W[g]
        return out * self.ysd + self.ymu


def _r2(P, Y):
    return float((1 - ((P - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)).mean())


def metrics(P, Y):
    """P, Y: (N, 8) in raw units. R^2 per group, position errors in simulator units, circular angle error."""
    m = {f"r2_{g}": _r2(P[:, c], Y[:, c]) for g, c in GROUPS.items()}
    m["agent_err"] = float((P[:, 0:2] - Y[:, 0:2]).norm(dim=1).mean())
    m["block_err"] = float((P[:, 2:4] - Y[:, 2:4]).norm(dim=1).mean())
    d = torch.atan2(P[:, 4], P[:, 5]) - torch.atan2(Y[:, 4], Y[:, 5])
    ang = torch.rad2deg(torch.atan2(torch.sin(d), torch.cos(d)).abs())
    m["angle_err_deg"], m["angle_within_20"] = float(ang.mean()), float((ang < 20).double().mean())
    return m


class Official:
    """LeWM loaded by stable-worldmodel (the official HF checkpoint), eval mode, its own BatchNorm statistics."""

    def __init__(self):
        import stable_worldmodel as swm
        self.m = swm.wm.utils.load_pretrained("hf_pusht").to(DEV).eval()

    def encode(self, img):
        return self.m.encode({"pixels": img[:, None]})["emb"][:, 0]

    def step(self, emb, act):
        return self.m.predict(emb, self.m.action_encoder(act))[:, -1]


class Ours:
    """A lewm_fm checkpoint at K = 1 (the one-step prediction), BatchNorm recalibrated as for planning."""

    def __init__(self, name, data):
        ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
        a = ck["args"]
        m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=1, A=2, head=a.get("flow_head", "mlp"),
                   share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False),
                   pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4), img=data.img,
                   grad_ckpt=False)
        m.load_state_dict(ck["model"])
        m.tau_ctx = a.get("tau_ctx", 1.0)
        recalib_bn(m.to(DEV), data, DEV)
        self.m = m.eval()
        self.g = torch.Generator(device=DEV)

    def encode(self, img):
        return self.m.encode(img)

    def step(self, emb, act):
        self.g.manual_seed(1)  # one fixed noise draw (common random numbers across models and windows)
        nz = torch.randn(emb.shape[0], emb.shape[1], self.m.D, device=emb.device, generator=self.g)
        return self.m.predict(emb, act, nz)[:, -1]


@torch.no_grad()
def encode_frames(model, data, rows, bs=256):
    px = data._h5()["pixels"]
    out = []
    for i in range(0, len(rows), bs):
        fr = torch.from_numpy(np.stack([px[int(r)] for r in rows[i:i + bs]])).permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out.append(model.encode(to_img(fr, DEV, size=data.img)).double())
    return torch.cat(out)


@torch.no_grad()
def rollout(model, data, starts):
    """3 real frames, then R model steps with the dataset actions; returns predicted latents (N, R, D)."""
    preds = []
    for i in range(0, len(starts), 128):
        s = starts[i:i + 128]
        pix, act, _ = data.get(s, P=H - 1 + R)
        B = len(s)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            emb = model.encode(to_img(pix[:, :H].flatten(0, 1), DEV, size=data.img)).view(B, H, -1).float()
        act = act.to(DEV)
        out = []
        for k in range(R):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                nxt = model.step(emb[:, -H:], act[:, k:k + H]).float()
            out.append(nxt)
            emb = torch.cat([emb, nxt[:, None]], 1)
        preds.append(torch.stack(out, 1).double())
    return torch.cat(preds)


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    data = LeWMPushT(H)
    with __import__("h5py").File(data.ds.h5_path, "r") as f:
        raw = f["state"][:].astype(np.float64)
    rng = np.random.default_rng(0)
    fit_rows = np.sort(rng.choice(data.train_starts, N_FIT, replace=False))
    test_rows = np.sort(rng.choice(data.val_starts, N_TEST, replace=False))
    # rollout windows: 3 history + 5 future frames inside one episode
    span = FS * (H - 1 + R)
    ok = data.val_starts[(data.val_starts + span < len(data.ep_idx))]
    ok = ok[data.ep_idx[ok + span] == data.ep_idx[ok]]
    roll = np.sort(rng.choice(ok, N_ROLL, replace=False))
    Yfit, Ytest = (torch.from_numpy(targets(raw[r])).to(DEV) for r in (fit_rows, test_rows))
    for name in sys.argv[2:]:
        t0 = time.time()
        model = Official() if name == "official" else Ours(name, data)
        Zfit, Ztest = encode_frames(model, data, fit_rows), encode_frames(model, data, test_rows)
        probe = KRR().fit(Zfit, Yfit, np.random.default_rng(1))
        res = {"model": name, "n_fit": N_FIT, "n_test": N_TEST, "n_roll": N_ROLL,
               "probe_params": {g: list(p) for g, p in probe.params.items()},
               "encoder": metrics(probe.predict(Ztest), Ytest)}
        res["score"] = float(np.mean([res["encoder"][f"r2_{g}"] for g in SCORED]))
        Zr = rollout(model, data, roll)
        res["rollout"] = {}
        for k in range(R):
            Ytrue = torch.from_numpy(targets(raw[roll + FS * (H + k)])).to(DEV)
            res["rollout"][f"h{k + 1}"] = metrics(probe.predict(Zr[:, k]), Ytrue)
        res["sec"] = time.time() - t0
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
        e, r5 = res["encoder"], res["rollout"][f"h{R}"]
        print(f"{name:22s} score {res['score']:.3f} | R2 agent {e['r2_agent_pos']:.3f} block {e['r2_block_pos']:.3f} "
              f"angle {e['r2_angle']:.3f} vel {e['r2_agent_vel']:.3f} | err agent {e['agent_err']:.1f} block "
              f"{e['block_err']:.1f} angle {e['angle_err_deg']:.1f}deg ({100 * e['angle_within_20']:.0f}% <20) | "
              f"h{R}: block {r5['block_err']:.1f} agent {r5['agent_err']:.1f} angle {r5['angle_err_deg']:.1f}deg "
              f"| {res['sec']:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache() if DEV == "cuda" else None


if __name__ == "__main__":
    main()
