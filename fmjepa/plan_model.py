"""Planning adapter: exposes an FMJEPA checkpoint through the `get_cost` interface used by
stable_worldmodel's CEM solver (same contract as jepa.JEPA.get_cost), so eval.py can run MPC.

Export:  python fmjepa/plan_model.py export <run_name> [K]
  -> ~/.stable_worldmodel/checkpoints/fmplan_<run_name>/{weights.pt, config.json}
Eval:    python eval.py policy=fmplan_<run_name>/weights.pt eval.img_size=112
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import FMJEPA  # noqa: E402


class FMJEPAPlan(nn.Module):
    def __init__(self, model_kwargs, z_norm=True, K_enc=2, K_pred=4, H=3, pred_resid=True, det=False,
                 enc_noise="rand", seed=0, seq=False, tau_ctx=0.9):
        super().__init__()
        self.m = FMJEPA(**model_kwargs)
        self.m.z_norm = z_norm
        self.K_enc, self.K_pred, self.H = K_enc, K_pred, H
        self.pred_resid, self.det, self.enc_noise, self.seed = pred_resid, det, enc_noise, seed
        self.seq, self.tau_ctx = seq, tau_ctx

    def _noise(self, n, L, dev, off):
        if self.det or (off == 0 and self.enc_noise == "zero"):
            return torch.zeros(n, L, self.m.D, device=dev)
        g = torch.Generator(device=dev).manual_seed(self.seed + off)
        # one shared noise vector for every frame / candidate: common random numbers
        return torch.randn(1, L, self.m.D, device=dev, generator=g).expand(n, L, self.m.D)

    @torch.no_grad()
    def _encode(self, pix):  # pix (N, C, H, W), already ImageNet-normalized
        f = self.m.frame_feats(pix.float())
        return self.m.encode(f, self._noise(len(pix), 1, pix.device, 0), self.K_enc)[:, 0]

    @torch.no_grad()
    def get_cost(self, info_dict, action_candidates):
        dev = next(self.parameters()).device
        B, S, T = action_candidates.shape[:3]
        pix = info_dict["pixels"].to(dev)[:, 0, -1]  # (B, C, H, W): current frame
        goal = info_dict["goal"].to(dev)[:, 0, -1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z0 = self._encode(pix)
            zg = self._encode(goal)
        D, H = self.m.D, self.H
        a = action_candidates.to(dev).float().reshape(B * S, T, -1)
        if self.seq:
            # causal predictor trained on all prefix lengths: start from the single real frame and
            # grow the window to H (no padding), fixed context noise = common random numbers
            win = z0.float()[:, None, None].expand(B, S, 1, D).reshape(B * S, 1, D)
            hact = a[:, :0]
            cn = self._noise(B * S, H, dev, 2)
            for k in range(T):
                a_in = torch.cat([hact, a[:, k:k + 1]], 1)
                nz = self._noise(B * S, 1, dev, 1 + 10 * k)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zh = self.m.predict_seq(win, a_in, nz, self.K_pred, tau_ctx=self.tau_ctx,
                                            ctx_noise=cn[:, :win.size(1)], resid=self.pred_resid).float()[:, 0]
                win = torch.cat([win, zh[:, None]], 1)[:, -H:]
                hact = a_in[:, -(H - 1):] if H > 1 else a_in[:, :0]
            zg = zg.float()[:, None].expand(B, S, D).reshape(B * S, D)
            return F.mse_loss(win[:, -1], zg, reduction="none").sum(-1).view(B, S)
        win = z0.float()[:, None, None].expand(B, S, H, D).reshape(B * S, H, D)  # pad history
        hact = torch.zeros(B * S, H - 1, a.size(-1), device=dev)
        nz = self._noise(B * S, 1, dev, 1)
        for k in range(T):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                base = win[:, -1:] if self.pred_resid else None
                zh = self.m.predict(self.m.zctx_feats(win, hact if H > 1 else None), a[:, k:k + 1], nz,
                                    1 if self.det else self.K_pred, base=base).float()[:, 0]
            win = torch.cat([win[:, 1:], zh[:, None]], 1)
            if H > 1:
                hact = torch.cat([hact[:, 1:], a[:, k:k + 1]], 1)
        zg = zg.float()[:, None].expand(B, S, D).reshape(B * S, D)
        return F.mse_loss(win[:, -1], zg, reduction="none").sum(-1).view(B, S)


def export(run, K=4):
    ck = torch.load(Path.home() / f".stable_worldmodel/fmjepa_ckpt/{run}.pt", map_location="cpu")
    a = ck["args"]
    mk = dict(P=a["P"], depth_enc=a["depth_enc"], depth_pred=a["depth_pred"], head=a["head"],
              gate_init=a["gate_init"], H=a["H"], W=a["W"], heads=a["heads"], patch=a["patch"],
              head_hidden=a["head_hidden"], seq=a.get("seq", False))
    cfg = {"_target_": "fmjepa.plan_model.FMJEPAPlan", "model_kwargs": mk, "z_norm": a["z_norm"],
           "K_enc": a["K_enc"], "K_pred": K, "H": a["H"], "pred_resid": a["pred_resid"], "det": a["det"],
           "enc_noise": a["enc_noise"], "seq": a.get("seq", False), "tau_ctx": a.get("tau_ctx", 0.9)}
    out = Path.home() / f".stable_worldmodel/checkpoints/fmplan_{run}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    torch.save({f"m.{k}": v for k, v in ck["model"].items()}, out / "weights.pt")
    print("exported", out)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
