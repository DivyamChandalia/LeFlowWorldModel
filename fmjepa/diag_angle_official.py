"""Block-angle probe on the OFFICIAL LeWM Push-T checkpoint (huggingface.co/quentinll/lewm-pusht, weights.pt +
config.json in ~/.stable_worldmodel/checkpoints/hf_pusht/), on the same 112 px frames and split as diag_angle.py
(RandomState(0): 6144 training-window frames to fit, 2048 validation-window frames to test; targets = normalised
sin/cos of the block angle). Reports ridge and MLP R^2 (MLP averaged over three seeds) and the mean circular error.
The official model was trained at 224 px; frames are encoded at 112 px with interpolated position encodings, as in
LeWM's own planning code. usage: diag_angle_official.py [ckpt_dir]"""
import json
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor

from lewm_fm import make_data
from train import to_img

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".stable_worldmodel/checkpoints/hf_pusht"
cfg = json.load(open(ck_dir / "config.json"))
model = hydra.utils.instantiate(cfg)
model.load_state_dict(torch.load(ck_dir / "weights.pt", map_location="cpu", weights_only=True), strict=True)
model = model.to(dev).eval()
data = make_data("pusht", 3)


@torch.no_grad()
def feats(starts, bs=128):
    Z, S = [], []
    for i in range(0, len(starts), bs):
        pix, _, st = data.get(starts[i:i + bs], P=0)
        x = to_img(pix[:, 0], dev)[:, None]  # (B, 1, 3, H, W), ImageNet-normalised as in training
        Z.append(model.encode({"pixels": x})["emb"][:, 0].float().cpu())
        S.append(st[:, 0, 4:6].float())
    return torch.cat(Z).numpy(), torch.cat(S).numpy()


rs = np.random.RandomState(0)
Xf, Yf = feats(rs.choice(data.train_starts, 6144, replace=False))
Xt, Yt = feats(rs.choice(data.val_starts, min(2048, len(data.val_starts)), replace=False))
mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
Xf, Xt = (Xf - mu) / sd, (Xt - mu) / sd
sm, ss = data.state_mean[4:6], data.state_scale[4:6]
ang = lambda Y: np.arctan2(*(Y * ss + sm).T)


def report(tag, P):
    d = ang(P) - ang(Yt)
    return f"{tag} R2 {r2_score(Yt, P):.3f} circ_err {np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d)))).mean():.1f}deg"


out = [report("ridge", Ridge(alpha=1.0).fit(Xf, Yf).predict(Xt))]
mlps = [MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=500, early_stopping=True, random_state=s).fit(Xf, Yf).predict(Xt)
        for s in range(3)]
r2s = [r2_score(Yt, P) for P in mlps]
out.append(f"mlp R2 {np.mean(r2s):.3f} (seeds {', '.join(f'{r:.3f}' for r in r2s)})")
print("ANGLE official_lewm_pusht " + " | ".join(out), flush=True)
