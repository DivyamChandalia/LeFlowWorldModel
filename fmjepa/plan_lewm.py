"""Planning adapter for fmjepa/lewm_fm.py checkpoints.

Subclasses LeWM's own jepa.JEPA, so rollout / criterion / get_cost (history truncation, cost on the last
predicted latent) are LeWM's code verbatim. Only encode/predict add the optional flow heads. Flow noise uses
common random numbers: one fixed draw shared by every CEM candidate, so candidates differ only by actions.

Export:  python fmjepa/plan_lewm.py export <run_name>
  -> ~/.stable_worldmodel/checkpoints/fmplan_<run_name>/{weights.pt, config.json}
Eval:    python eval.py policy=fmplan_<run_name>/weights.pt eval.img_size=112
         (v2 Push-T models are 224 px, eval.py's default: cd external/le-wm && PYTHONPATH=<repo>
          python eval.py --config-name=pusht.yaml policy=fmplan_<run_name>/weights.pt +cache_dir=null)
"""
import json
import sys
from pathlib import Path

import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from jepa import JEPA  # noqa: E402
from lewm_fm import LeWMFM, hist_ctx, make_data, recalib_bn  # noqa: E402


class LeWMFMPlan(JEPA):
    def __init__(self, enc="det", pred="det", H=3, K_enc=2, K_pred=4, seed=0, A=2, head="mlp", share=True,
                 df=False, tau_ctx=1.0, shortcut=False, enc_zero=False, pred_direct=False, flow_depth=4,
                 n_samples=1, beta=0.0, cost_mode="last", act_ada=False, img=112):
        # img: the ViT's input size (v2 Push-T models: 224 px, LeWM's own data; v1 and teleport: 112) -- it sets the
        # size of the position-embedding table, so it must match the checkpoint (configs without it: 112, as before)
        m = LeWMFM(enc, pred, H=H, K_enc=K_enc, K_pred=K_pred, A=A, head=head, share=share, df=df,
                   shortcut=shortcut, pred_direct=pred_direct, flow_depth=flow_depth, img=img, grad_ckpt=False)
        self.pred_direct = pred_direct
        self.H_ctx = H  # history slots the predictor was trained with
        self.act_ada = act_ada  # seq head: [z, E(a)] history tokens (per-token action AdaLN)
        m.tau_ctx = tau_ctx
        self.m_hist_in = m.hist_in  # bound to m; uses m.tau_emb (registered below)
        super().__init__(m.encoder, m.predictor, m.action_encoder, m.projector, m.pred_proj)
        self.enc_flow, self.pred_flow = m.enc_flow, m.pred_flow
        self.K_enc, self.K_pred, self.seed, self.D = K_enc, K_pred, seed, m.D
        self.xattn = m.xattn
        self.epic = getattr(m, "epic", False)
        self.separate_actions = m.separate_actions
        self.enc_zero = enc_zero
        self.tau_emb = m.tau_emb
        self.n_samples, self.beta = n_samples, beta  # EpicWorldModel-style planning (n_samples > 1)
        self.tau = None  # latent goal tolerance for cost_mode "prob" (set by the caller)
        self.cost_mode = cost_mode  # "last" (LeWM: last predicted step) | "min" (closest approach) | "mean" (all predicted steps)

    def _shaped(self, info_dict, cost):
        if self.cost_mode == "last":
            return cost
        P = info_dict["predicted_emb"].float()  # (B, S, Hctx + n_pred, D)
        g = info_dict["goal_emb"][..., -1:, :].float()  # (B, S, 1, D)
        d = (P[:, :, info_dict["pixels"].size(2):] - g).pow(2).sum(-1)  # predicted steps only
        return d.min(-1).values if self.cost_mode == "min" else d.mean(-1)

    def get_cost(self, info_dict, action_candidates):
        """n_samples == 1: LeWM's cost (one common-random-number draw). n_samples = N > 1 (EpicWorldModel, Eq. 18 +
        App. B): roll every candidate out with N noise draws (draw n is shared by all candidates, so candidates
        differ only by actions); goal cost = mean_n ||z_hat_n - z_g||^2; uncertainty U = mean over dims of the
        sample variance of z_hat across draws; both z-scored across candidates; cost = goal_z - beta * U_z.
        beta = 0 is plain expected-cost planning."""
        if self.cost_mode != "prob" and (self.n_samples <= 1 or self.pred_flow is None):
            return self._shaped(info_dict, super().get_cost(info_dict, action_candidates))
        base, preds, goal = self.seed, [], None
        h0 = info_dict["pixels"].size(2)
        try:
            for n in range(self.n_samples):
                self.seed = base + 7919 * n
                info = {k: v for k, v in info_dict.items()}
                super().get_cost(info, action_candidates)
                preds.append(info["predicted_emb"][..., h0:, :].float())  # (B, S, n_pred, D)
                if goal is None:
                    goal = info["goal_emb"][..., -1, :].float()
        finally:
            self.seed = base
        Pt = torch.stack(preds)  # (N, B, S, n_pred, D)
        dt = (Pt - goal[None, :, :, None]).pow(2).sum(-1)  # (N, B, S, n_pred)
        if self.cost_mode == "prob":
            # success-probability planning: a sample "reaches" the goal if its closest approach is within tau (latent
            # squared distance calibrated on goal-tolerance pairs); P_hat = mean over samples (soft indicator);
            # cost = -P_hat, ties among P_hat ~ 0 broken by the expected closest-approach distance
            dmin = dt.min(-1).values  # (N, B, S)
            p = torch.sigmoid((self.tau - dmin) / (0.25 * self.tau)).mean(0)
            z = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)
            return -p + 1e-3 * z(dmin.mean(0))
        if self.cost_mode == "min":
            return dt.min(-1).values.mean(0)  # expected closest approach
        P = Pt[..., -1, :]  # (N, B, S, D)
        g = (P - goal).pow(2).sum(-1).mean(0)  # (B, S)
        U = P.var(0).mean(-1)  # (B, S)
        z = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)
        return z(g) - self.beta * z(U) if self.beta > 0 else g

    def _crn(self, n, ref, off):
        g = torch.Generator(device=ref.device).manual_seed(self.seed + off)
        return torch.randn(1, self.D, device=ref.device, generator=g).expand(n, self.D).to(ref.dtype)

    def encode(self, info):
        if self.xattn and self.enc_flow is not None:  # flow cross-attends to the frame's patch tokens: needs the full ViT output
            pixels = info["pixels"].float()
            b = pixels.size(0)
            h = self.encoder(rearrange(pixels, "b t ... -> (b t) ..."), interpolate_pos_encoding=True).last_hidden_state
            c = self.projector(h[:, 0])
            if self.enc_zero:
                z = self.enc_flow(torch.zeros_like(c), torch.zeros(len(c), device=c.device), c, h[:, 1:])
            else:
                z = self.enc_flow.sample(c, self._crn(len(c), c, 0), self.K_enc, h[:, 1:])
            info["emb"] = rearrange(z, "(b t) d -> b t d", b=b)
            if "action" in info:
                info["act_emb"] = self.action_encoder(info["action"])
            return info
        info = super().encode(info)
        if self.enc_flow is not None:
            e = info["emb"]
            c = rearrange(e, "b t d -> (b t) d")
            z = self.enc_flow.sample(c, self._crn(len(c), c, 0), self.K_enc)
            info["emb"] = rearrange(z, "(b t) d -> b t d", b=e.size(0))
        return info

    def predict(self, emb, act_emb):
        if self.tau_emb is not None:  # diffusion-forcing history input at tau_ctx, CRN noise
            n = self._crn(emb.shape[0] * emb.shape[1], emb, 2).view_as(emb)
            emb = self.m_hist_in(emb, noise=n)
        c = act_emb if self.pred_direct else super().predict(emb, act_emb)  # LeWM predictor + pred_proj
        if self.pred_flow is None:
            return c
        B = c.size(0)
        cf = rearrange(c, "b t d -> (b t) d")
        if self.epic or self.separate_actions or self.act_ada:
            ctx_in = torch.cat([emb, act_emb.to(emb.dtype)], -1)
        else:
            ctx_in = emb + act_emb.to(emb.dtype) if self.pred_direct else emb
        ctx, mask = hist_ctx(ctx_in, self.H_ctx) if self.xattn else (None, None)  # trained slot positions
        z = self.pred_flow.sample(cf, self._crn(len(cf), cf, 1), self.K_pred, ctx, mask)
        return rearrange(z, "(b t) d -> b t d", b=B)


def export(run, K_pred=None, n_samples=1, beta=0.0, name=None, cost_mode="last"):
    ck = torch.load(Path.home() / f".stable_worldmodel/fmjepa_ckpt/{run}.pt", map_location="cpu", weights_only=True)
    a = ck["args"]
    cfg = {"_target_": "fmjepa.plan_lewm.LeWMFMPlan", "enc": a["enc"], "pred": a["pred"], "H": a["H"],
           "K_enc": a["K_enc"], "K_pred": K_pred or a["K_pred"], "head": a.get("flow_head", "mlp"),
           "share": not a.get("unshared", False), "df": a.get("df", False), "tau_ctx": a.get("tau_ctx", 1.0),
           "shortcut": a.get("shortcut", False), "enc_zero": a.get("enc_zero", False),
           "pred_direct": a.get("pred_direct", False), "flow_depth": a.get("flow_depth", 4),
           "n_samples": n_samples, "beta": beta, "cost_mode": cost_mode, "act_ada": bool(a.get("seq_act_ada", False))}
    data = make_data(a.get("data", "pusht"), a["H"])
    cfg["img"] = getattr(data, "img", 112)  # the size the model was trained at (lewm_fm.py: img=data.img)
    out = Path.home() / f".stable_worldmodel/checkpoints/fmplan_{name or run}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    m = LeWMFM(a["enc"], a["pred"], H=a["H"], K_enc=a["K_enc"], K_pred=a["K_pred"], A=getattr(data, "A", 2),
               head=a.get("flow_head", "mlp"), share=not a.get("unshared", False), df=a.get("df", False), shortcut=a.get("shortcut", False), pred_direct=a.get("pred_direct", False), flow_depth=a.get("flow_depth", 4),
               img=cfg["img"], grad_ckpt=False)
    m.load_state_dict(ck["model"])
    m.enc_zero = a.get("enc_zero", False)
    recalib_bn(m.cuda(), data, "cuda")  # precise BN (older ckpts were saved with lagging EMA stats)
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, out / "weights.pt")
    print("exported", out)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        # export <run> [K_pred] [n_samples] [beta] [name] [cost_mode]
        av = sys.argv[3:]
        export(sys.argv[2], int(av[0]) if len(av) > 0 else None, int(av[1]) if len(av) > 1 else 1,
               float(av[2]) if len(av) > 2 else 0.0, av[3] if len(av) > 3 else None, av[4] if len(av) > 4 else "last")
