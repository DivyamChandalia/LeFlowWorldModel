"""Push-T block-angle probes on real frames, one protocol for every encoder (paper Sec. VII, angle paragraph).
Fit on 6144 training-window frames, test on 2048 validation-window frames; targets = the (normalised) sin/cos of the
block angle (state dims 4:6). Reports ridge (linear) and RBF kernel-ridge R^2 (mean over sin/cos) and the mean circular
error of the decoded angle. usage: diag_angle.py <run> [<run> ...]"""
import sys
import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from lewm_fm import CKPT, LeWMFM, make_data, recalib_bn
from train import to_img

dev = "cuda"


def run(name, n_fit=6144, n_test=2048, bs=128):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    data = make_data(a.get("data", "pusht"), a["H"])
    m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=1, A=getattr(data, "A", 2),
               head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False),
               shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False),
               flow_depth=a.get("flow_depth", 4)).to(dev)
    m.load_state_dict(ck["model"]); del ck
    m.enc_zero = a.get("enc_zero", False)
    recalib_bn(m, data, dev, bs=32, n_batches=64); m.eval()
    g = torch.Generator(device=dev).manual_seed(2)

    @torch.no_grad()
    def feats(starts):
        Z, S = [], []
        for i in range(0, len(starts), bs):
            pix, _, st = data.get(starts[i:i + bs], P=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                Z.append(m.encode(to_img(pix[:, 0], dev), torch.randn(len(pix), m.D, device=dev, generator=g)).float().cpu())
            S.append(st[:, 0, 4:6].float())
        return torch.cat(Z).numpy(), torch.cat(S).numpy()

    rs = np.random.RandomState(0)
    Xf, Yf = feats(rs.choice(data.train_starts, n_fit, replace=False))
    Xt, Yt = feats(rs.choice(data.val_starts, min(n_test, len(data.val_starts)), replace=False))
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Xf, Xt = (Xf - mu) / sd, (Xt - mu) / sd
    sm, ss = data.state_mean[4:6], data.state_scale[4:6]
    ang = lambda Y: np.arctan2(*(Y * ss + sm).T)
    out = []
    for tag, reg in (("ridge", Ridge(alpha=1.0)), ("rbf", KernelRidge(kernel="rbf", alpha=1.0, gamma=1.0 / Xf.shape[1]))):
        P = reg.fit(Xf, Yf).predict(Xt)
        d = ang(P) - ang(Yt)
        err = np.degrees(np.abs(np.arctan2(np.sin(d), np.cos(d)))).mean()
        out.append(f"{tag} R2 {r2_score(Yt, P):.3f} circ_err {err:.1f}deg")
    print(f"ANGLE {name:24s} " + " | ".join(out), flush=True)


for n in sys.argv[1:]:
    run(n)
