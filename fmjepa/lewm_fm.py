"""LeWM with flow-matching projectors.

LeWM (unchanged):  z = projector(ViT(o)_cls);  z_hat = pred_proj(ARPredictor(z_{1:H}, a_{1:H}))
                   L = || z_hat - z_{2:H+1} ||^2 + lambda * SIGReg(z)          (end to end, target with grad)

Flow version: a conditional flow (x-prediction, linear path x_s = (1-s) eps + s x) on top of each LeWM projection:
  encoder   z     = ODE_{eps -> z}( F_enc(x, s | projector(ViT(o)_cls)) )      -- the frame is the ONLY condition
  predictor z_hat = ODE_{eta -> z}( F_pred(x, s | pred_proj(ARPredictor(z, a))) ) -- trained with the FM loss below
  L = E_{s, eta} || F_pred(x_s, s | c) - z_{t+1} ||^2 + lambda * SIGReg(z)
At s = 0 the FM term is LeWM's prediction MSE; SIGReg sits on the latent between encoder and predictor (JEPA
position). Conditioning the flows on LeWM's BatchNorm projections matters: raw ViT CLS features have ~1e-3 batch
variance at init, so a flow fed raw CLS + unit noise satisfies SIGReg by passing the noise through (run L1).
--enc det / --pred det drop the flow heads, so LeWM is the all-det special case of this file.
"""
import argparse
import copy
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
import stable_pretraining as spt  # noqa: E402
from module import ARPredictor, Embedder, MLP, SIGReg  # noqa: E402
from train import Data, to_img, ridge_fit, ridge_pred, r2, GROUPS, eff_rank, FS  # noqa: E402

RUNS = Path(os.environ.get("FMJEPA_RUNS", ROOT / "runs"))  # v2 reruns write elsewhere, keeping the archive intact
CKPT = Path(os.environ.get("FMJEPA_CKPT", Path.home() / ".stable_worldmodel/fmjepa_ckpt"))


def temb(s, dim=128):
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=s.device) / half)
    a = s.float()[:, None] * 1000.0 * f[None]
    return torch.cat([a.cos(), a.sin()], -1)


class ResBlock(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, h):
        return h + self.net(h)


class FlowHead(nn.Module):
    """Conditional x-prediction flow F(x_s, s | c) -> x_1. Condition enters at the input (no zero-init
    gates, no batch statistics inside the time-conditioned net)."""

    def __init__(self, D, C, width=512, hidden=2048, depth=2):
        super().__init__()
        self.D = D
        self.inp = nn.Linear(D + C + 128, width)
        self.blocks = nn.ModuleList([ResBlock(width, hidden) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))

    def forward(self, x, s, c, ctx=None, mask=None):
        h = self.inp(torch.cat([x, c, temb(s).to(x.dtype)], -1))
        for b in self.blocks:
            h = b(h)
        return self.out(h)

    def sample(self, c, noise, K, ctx=None, mask=None):
        x = noise
        for i in range(K):
            s = i / K
            xh = self(x, torch.full((len(x),), s, device=x.device), c, ctx, mask)
            x = x + (xh - x) / (1.0 - s) * (1.0 / K)
        return x


class AdaResBlock(nn.Module):
    """Residual MLP block whose LayerNorm shift/scale and residual gate come from the condition (DiT/MAR-style), so
    the condition steers every block instead of entering once at the input. Gates start at 1, modulation at 0."""

    def __init__(self, d, hidden):
        super().__init__()
        self.n = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        self.ada = nn.Linear(d, 3 * d)
        nn.init.zeros_(self.ada.weight)
        with torch.no_grad():
            self.ada.bias.zero_()
            self.ada.bias[2 * d:] = 1.0

    def forward(self, h, cond):
        sh, sc, g = self.ada(cond).chunk(3, -1)
        return h + g * self.mlp(self.n(h) * (1 + sc) + sh)


class AdaFlowHead(FlowHead):
    """Flow net with the condition (and time) at every layer: input concat, adaptive LayerNorm + gate in every
    residual block, adaptive LayerNorm at the output. In enc="shared" mode this ONE module is both the encoder's
    flow and the predictor's flow (identical architecture and weights; only the conditioning vector differs)."""

    def __init__(self, D, C, width=512, hidden=2048, depth=2):
        nn.Module.__init__(self)
        self.D = D
        self.inp = nn.Linear(D + C + 128, width)
        self.cond = nn.Sequential(nn.Linear(C + 128, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([AdaResBlock(width, hidden) for _ in range(depth)])
        self.out_n = nn.LayerNorm(width, elementwise_affine=False)
        self.out_ada = nn.Linear(width, 2 * width)  # conditioned output layer (shift, scale), starts at identity
        nn.init.zeros_(self.out_ada.weight)
        nn.init.zeros_(self.out_ada.bias)
        self.out = nn.Linear(width, D)

    def forward(self, x, s, c, ctx=None, mask=None):
        te = temb(s).to(x.dtype)
        h = self.inp(torch.cat([x, c, te], -1))  # condition at the input ...
        cond = self.cond(torch.cat([c, te], -1))
        for b in self.blocks:  # ... in every block ...
            h = b(h, cond)
        sh, sc = self.out_ada(cond).chunk(2, -1)  # ... and at the output layer
        return self.out(self.out_n(h) * (1 + sc) + sh)


class XAttnBlock(nn.Module):
    """Latent token block: cross-attention to context tokens + MLP, each with adaptive LayerNorm (shift, scale)
    and a gate from the condition."""

    def __init__(self, W, heads, mlp_ratio=4):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(W, elementwise_affine=False)
        self.nc = nn.LayerNorm(W)
        self.q, self.kv, self.proj = nn.Linear(W, W), nn.Linear(W, 2 * W), nn.Linear(W, W)
        self.n2 = nn.LayerNorm(W, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(W, W * mlp_ratio), nn.GELU(), nn.Linear(W * mlp_ratio, W))
        self.ada = nn.Linear(W, 6 * W)
        nn.init.zeros_(self.ada.weight)
        with torch.no_grad():
            self.ada.bias.zero_()
            self.ada.bias[2 * W:3 * W] = 1.0
            self.ada.bias[5 * W:] = 1.0

    def forward(self, h, ctx, mask, cond):  # h (N, W), ctx (N, L, W), mask (N, L) bool or None
        N, L, W = ctx.shape
        dh = W // self.h
        s1, c1, g1, s2, c2, g2 = self.ada(cond).chunk(6, -1)
        q = self.q(self.n1(h) * (1 + c1) + s1).view(N, self.h, 1, dh)
        k, v = self.kv(self.nc(ctx)).view(N, L, 2, self.h, dh).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=am).reshape(N, W)
        h = h + g1 * self.proj(o)
        return h + g2 * self.mlp(self.n2(h) * (1 + c2) + s2)


class XAttnFlowHead(nn.Module):
    """Flow net F(x_s, s | c, ctx): the latent token cross-attends to a set of context tokens in every block, and
    (c, time) modulate every layer. The encoder calls it with ctx = its frame's ViT patch tokens; the predictor
    with ctx = the previous latents (encoder outputs in training, its own previous predictions in rollouts).
    Same module, same weights; no mode input. Context slots carry a learned position embedding (patch index,
    or recency for latents: slot 0 = most recent)."""

    def __init__(self, D, C, W=256, depth=4, heads=4, max_ctx=64, shortcut=False):
        super().__init__()
        self.D = D
        # shortcut models (Frans et al. 2024 / Dreamer 4): the step size d conditions every layer with the time
        self.sc, self.d_min = shortcut, 1.0 / 8
        if shortcut:
            self.d_emb = nn.Sequential(nn.Linear(128, W), nn.SiLU(), nn.Linear(W, W))
            nn.init.zeros_(self.d_emb[-1].weight)
            nn.init.zeros_(self.d_emb[-1].bias)
        self.inp = nn.Linear(D + C + 128, W)
        self.cond = nn.Sequential(nn.Linear(C + 128, W), nn.SiLU(), nn.Linear(W, W))
        self.ctx_in = nn.Linear(D, W)
        self.ctx_pos = nn.Parameter(torch.zeros(1, max_ctx, W))
        nn.init.normal_(self.ctx_pos, std=0.02)
        self.blocks = nn.ModuleList([XAttnBlock(W, heads) for _ in range(depth)])
        self.out_n = nn.LayerNorm(W, elementwise_affine=False)
        self.out_ada = nn.Linear(W, 2 * W)
        nn.init.zeros_(self.out_ada.weight)
        nn.init.zeros_(self.out_ada.bias)
        self.out = nn.Linear(W, D)

    def forward(self, x, s, c, ctx=None, mask=None, d=None):
        te = temb(s).to(x.dtype)
        h = self.inp(torch.cat([x, c, te], -1))
        cond = self.cond(torch.cat([c, te], -1))
        if self.sc:
            if d is None:
                d = torch.full_like(s, self.d_min)
            cond = cond + self.d_emb(temb(d).to(x.dtype))
        kv = self.ctx_in(ctx.to(x.dtype)) + self.ctx_pos[:, :ctx.size(1)].to(x.dtype)
        for b in self.blocks:
            h = b(h, kv, mask, cond)
        sh, sc = self.out_ada(cond).chunk(2, -1)
        return self.out(self.out_n(h) * (1 + sc) + sh)

    def sample(self, c, noise, K, ctx=None, mask=None):
        x = noise
        for i in range(K):
            s = i / K
            sv = torch.full((len(x),), s, device=x.device)
            # shortcut: step size 1/K; force_dmin evaluates every step at the finest trained step size instead
            # (K=1 + force_dmin = the s=0 mean prediction, the counterpart of the non-shortcut K=1 output)
            dv = (torch.full_like(sv, self.d_min if getattr(self, "force_dmin", False) else 1.0 / K)
                  if self.sc else None)
            xh = self(x, sv, c, ctx, mask, dv)
            x = x + (xh - x) / (1.0 - s) * (1.0 / K)
        return x


def rotate_positions(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class SelfAttnBlock(nn.Module):
    """DiT block over a token sequence: masked self-attention + MLP, each with per-token adaptive LayerNorm
    (shift, scale) and a gate from that token's condition."""

    def __init__(self, W, heads, mlp_ratio=4):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(W, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(W, 3 * W), nn.Linear(W, W)
        self.n2 = nn.LayerNorm(W, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(W, W * mlp_ratio), nn.GELU(), nn.Linear(W * mlp_ratio, W))
        self.ada = nn.Linear(W, 6 * W)
        nn.init.zeros_(self.ada.weight)
        with torch.no_grad():
            self.ada.bias.zero_()
            self.ada.bias[2 * W:3 * W] = 1.0
            self.ada.bias[5 * W:] = 1.0

    def forward(self, h, cond, attn_mask, rope=None):  # h (N, L, W), cond (N, L, W), attn_mask (N, 1, L, L) bool
        N, L, W = h.shape
        dh = W // self.h
        s1, c1, g1, s2, c2, g2 = self.ada(cond).chunk(6, -1)
        q, k, v = self.qkv(self.n1(h) * (1 + c1) + s1).view(N, L, 3, self.h, dh).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = rotate_positions(q, *rope), rotate_positions(k, *rope)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2).reshape(N, L, W)
        h = h + g1 * self.proj(o)
        return h + g2 * self.mlp(self.n2(h) * (1 + c2) + s2)


class SeqFlowHead(nn.Module):
    """Predictor flow over a token sequence (Dreamer-4-style, one step at a time): [history latents (+ their
    action embeddings), query = x_s]. History tokens self-attend causally (each sees itself and older frames);
    the query attends to all of them. Per-token conditioning: history tokens get the 'clean' signal-level
    embedding, the query gets the flow time s (+ the conditioning vector c). Output: the query's x-prediction.
    Same interface as XAttnFlowHead: ctx (N, L, D) = history tokens most-recent-first, mask (N, L) valid."""

    def __init__(self, D, C, W=256, depth=6, heads=4, max_ctx=16, shortcut=False, separate_actions=False):
        super().__init__()
        # shortcut (Frans et al. 2024 / Dreamer 4): the step size d conditions the query token (added to its
        # conditioning vector, as in XAttnFlowHead); zero-init so a fresh shortcut head starts as the plain flow
        self.D, self.sc, self.d_min = D, shortcut, 1.0 / 8
        if shortcut:
            self.d_emb = nn.Sequential(nn.Linear(128, W), nn.SiLU(), nn.Linear(W, W))
            nn.init.zeros_(self.d_emb[-1].weight)
            nn.init.zeros_(self.d_emb[-1].bias)
        self.x_in = nn.Linear(D, W)
        self.h_in = nn.Linear(D, W)
        self.action_kv = None
        if separate_actions:
            self.heads = heads
            self.action_q = nn.Linear(W, W)
            self.action_kv = nn.Linear(D, 2 * W)
            self.action_out = nn.Linear(W, W)
            head_dim = W // heads
            inv_freq = 10000 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            self.register_buffer("rope_inv_freq", inv_freq, persistent=False)
        else:
            self.pos = nn.Parameter(torch.empty(1, max_ctx + 1, W))
            nn.init.normal_(self.pos, std=0.02)
        self.cond = nn.Sequential(nn.Linear(C + 128, W), nn.SiLU(), nn.Linear(W, W))
        self.blocks = nn.ModuleList([SelfAttnBlock(W, heads) for _ in range(depth)])
        self.out_n = nn.LayerNorm(W, elementwise_affine=False)
        self.out_ada = nn.Linear(W, 2 * W)
        nn.init.zeros_(self.out_ada.weight)
        nn.init.zeros_(self.out_ada.bias)
        self.out = nn.Linear(W, D)
        self.u_head = nn.Linear(W, 1)  # REC: learned log-variance u(s, context) (Kendall & Gal / EDM2-style weighting)
        nn.init.zeros_(self.u_head.weight)
        nn.init.zeros_(self.u_head.bias)
        self.u_detach = False  # u reads stop-gradient features: its own gradient trains only u_head

    def forward(self, x, s, c, ctx=None, mask=None, d=None, return_u=False, visual_keep=None):
        N, L, _ = ctx.shape
        dt = x.dtype
        act_ctx = ctx.shape[-1] == 2 * self.D  # [z, E(a)] per slot: each history token is AdaLN-conditioned on its own action (LeWM)
        cf = ctx.flip(1).to(dt)
        # sequence oldest -> newest history, then the query (ctx is most-recent-first)
        hist = self.h_in(cf[..., :self.D] if act_ctx else cf)
        tok = torch.cat([hist, self.x_in(x)[:, None]], 1)
        valid = torch.ones(N, L + 1, dtype=torch.bool, device=x.device)
        if mask is not None:
            valid[:, :L] = mask.flip(1)
        rope = None
        if self.action_kv is not None:
            # Same timestamps for visual and outgoing action blocks. Only the query reads actions.
            angles = torch.arange(L + 1, device=x.device)[:, None] * self.rope_inv_freq
            rope = cos, sin = angles.cos(), angles.sin()
            W = tok.shape[-1]
            q = self.action_q(tok[:, -1]).view(N, self.heads, 1, -1)
            k, v = self.action_kv(cf[..., self.D:]).view(N, L, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
            q = rotate_positions(q, cos[-1:], sin[-1:])
            k = rotate_positions(k, cos[:-1], sin[:-1])
            action_mask = None if mask is None else mask.flip(1)[:, None, None, :]
            update = F.scaled_dot_product_attention(q, k, v, attn_mask=action_mask).reshape(N, 1, W)
            tok = torch.cat([tok[:, :L], tok[:, -1:] + self.action_out(update)], 1)
        else:
            tok = tok + self.pos[:, :L + 1].to(dt)
        if visual_keep is not None:
            valid[:, :L] &= visual_keep.flip(1)
        # causal over positions + key validity (padding = invalid history slots)
        causal = torch.ones(L + 1, L + 1, dtype=torch.bool, device=x.device).tril()
        am = (causal[None] & valid[:, None, :])
        am = am | torch.eye(L + 1, dtype=torch.bool, device=x.device)[None]  # every token sees itself
        te_q = temb(s).to(dt)
        te_h = temb(torch.ones_like(s)).to(dt)
        cq = self.cond(torch.cat([c, te_q], -1))
        if self.sc:
            if d is None:
                d = torch.full_like(s, self.d_min)
            cq = cq + self.d_emb(temb(d).to(dt))
        if act_ctx and self.action_kv is None:
            ch = self.cond(torch.cat([cf[..., self.D:], te_h[:, None].expand(N, L, -1)], -1))
        else:
            ch = self.cond(torch.cat([torch.zeros_like(c), te_h], -1))[:, None].expand(N, L, -1)
        cond = torch.cat([ch, cq[:, None]], 1)
        h = tok
        for b in self.blocks:
            h = b(h, cond, am[:, None], rope)
        hq, cqq = h[:, -1], cq
        sh, sc = self.out_ada(cqq).chunk(2, -1)
        feat = self.out_n(hq) * (1 + sc) + sh
        if return_u:
            return self.out(feat), self.u_head(feat.detach() if self.u_detach else feat).squeeze(-1)
        return self.out(feat)

    sample = XAttnFlowHead.sample


class EpicFlowHead(SeqFlowHead):
    """EpicWorldModel's predictor (arXiv 2610.05996, Sec. 4.2), one future token per call (K = 1, rolled out
    autoregressively over action chunks): a causal transformer over [H history latents, the noised future latent]
    with learnable positional embeddings, per-token conditioning c_ctx = E(a_j) + t_tok for history token j (its
    own action chunk) and c_fut = t_tok for the future token, t_tok = TimeMLP(tau). Output: the future token's
    VELOCITY (rectified flow, v = z1 - z0); sampling = Euler on v. ctx (N, L, 2D) = [latent, action embedding]
    per history slot, most-recent-first (as hist_ctx gives it)."""

    def forward(self, x, s, c, ctx=None, mask=None, d=None):
        N, L, _ = ctx.shape
        dt = x.dtype
        D = self.D
        ctx = ctx.flip(1).to(dt)  # oldest -> newest
        tok = torch.cat([self.h_in(ctx[..., :D]), self.x_in(x)[:, None]], 1) + self.pos[:, :L + 1].to(dt)
        valid = torch.ones(N, L + 1, dtype=torch.bool, device=x.device)
        if mask is not None:
            valid[:, :L] = mask.flip(1)
        causal = torch.ones(L + 1, L + 1, dtype=torch.bool, device=x.device).tril()
        am = (causal[None] & valid[:, None, :]) | torch.eye(L + 1, dtype=torch.bool, device=x.device)[None]
        te = temb(s).to(dt)  # flow time tau, shared by every token of the sequence
        ch = self.cond(torch.cat([ctx[..., D:], te[:, None].expand(N, L, -1)], -1))  # c_t + t_tok
        cq = self.cond(torch.cat([torch.zeros_like(x), te], -1))  # t_tok only
        h = tok
        for b in self.blocks:
            h = b(h, torch.cat([ch, cq[:, None]], 1), am[:, None])
        sh, sc = self.out_ada(cq).chunk(2, -1)
        return self.out(self.out_n(h[:, -1]) * (1 + sc) + sh)  # velocity

    def sample(self, c, noise, K, ctx=None, mask=None):
        x = noise
        for i in range(K):
            x = x + self(x, torch.full((len(x),), i / K, device=x.device), c, ctx, mask) * (1.0 / K)
        return x


def hist_ctx(z, L=None):
    """z (B, T, D) causal window -> per-position context (B*T, L, D), most recent first, + validity mask.
    L = number of history slots (default T). Training always uses windows of T = H, so the seq head's positional
    embeddings index H slots; at inference with a shorter history (T < H, e.g. planning from 1 frame) pass L = H so the
    newest latent and the query keep their trained positions (extra slots are masked, as padded slots are in training)."""
    B, T, D = z.shape
    L = T if L is None or L < T else L
    j = torch.arange(T, device=z.device)
    k = torch.arange(L, device=z.device)
    idx = j[:, None] - k[None, :]  # slot k of position j holds latent j-k
    valid = idx >= 0
    ctx = z[:, idx.clamp(min=0)]  # (B, T, L, D)
    return ctx.reshape(B * T, L, D), valid[None].expand(B, T, L).reshape(B * T, L)


class LeWMFM(nn.Module):
    def load_state_dict(self, sd, strict=True, **kw):  # older checkpoints have no u_head: keep the fresh (zero) one
        own = self.state_dict()
        sd = dict(sd)
        for k in own:
            if k.endswith(("u_head.weight", "u_head.bias")) and k not in sd:
                sd[k] = own[k]
        return super().load_state_dict(sd, strict=strict, **kw)

    def __init__(self, enc="det", pred="det", D=192, H=3, img=112, K_enc=2, K_pred=4, A=2, head="mlp",
                 share=True, df=False, shortcut=False, pred_direct=False, flow_depth=4, grad_ckpt=True):
        super().__init__()
        self.shortcut = shortcut
        # pred_direct: no action transformer. The flow network itself is the dynamics model: conditioned on the
        # current action embedding (+ time) at every layer, cross-attending to the history latents + their actions
        self.pred_direct = pred_direct
        # diffusion forcing on the history: each history latent at its own signal level tau (1 = clean), told to
        # the predictor through an embedding; inference uses a fixed tau_ctx
        self.df, self.tau_ctx, self.df_tau_min = df, 1.0, 0.0
        self.hg_w, self.hg_tau = 0.0, 0.5  # history guidance (DFoT): w > 0 guides away from a noisier history
        self.tau_emb = nn.Sequential(nn.Linear(128, D), nn.SiLU(), nn.Linear(D, D)) if df else None
        Head = {"ada": AdaFlowHead, "xattn": XAttnFlowHead, "seq": SeqFlowHead, "seq_action": SeqFlowHead}.get(head, FlowHead)
        assert not shortcut or head in ("xattn", "seq"), "shortcut is implemented for the xattn and seq heads"
        if head == "xattn":
            Head = functools.partial(XAttnFlowHead, shortcut=shortcut, depth=flow_depth)
        elif head in ("seq", "seq_action"):
            Head = functools.partial(SeqFlowHead, shortcut=shortcut, depth=flow_depth, separate_actions=head == "seq_action")
        elif head == "epic":  # EpicWorldModel predictor: history tokens conditioned on their own actions
            assert pred_direct and enc == "det", "epic head: --pred_direct with a plain encoder"
            Head = functools.partial(EpicFlowHead, depth=flow_depth)
        self.epic = head == "epic"
        self.separate_actions = head == "seq_action"
        self.history_mask_prob = 0.0
        self.xattn = head in ("xattn", "seq", "seq_action", "epic")  # all take history-latent context tokens
        assert head not in ("seq", "seq_action", "epic") or enc == "det", "seq head is predictor-only (plain encoder)"
        assert not self.separate_actions or (pred_direct and pred == "fm"), "seq_action requires a direct flow predictor"
        assert not self.xattn or enc == "shared" or pred == "fm", "xattn head: shared flow or flow predictor"
        self.enc_kind, self.pred_kind, self.D, self.H = enc, pred, D, H
        self.K_enc, self.K_pred, self.img = K_enc, K_pred, img
        self.enc_fm_w = 1.0  # flow-consistency weight for enc="shared" (set from --enc_fm)
        self.pred_indep = False  # shared: predictor FM pass with its own per-sample noise/time
        self.flow_u, self.flow_beta, self.s_dist, self.s0_frac = False, 0.5, "uniform", 0.0  # REC loss options
        self.flow_beta_enc = None  # REC: separate beta for the encoder-target gradient path (None = flow_beta)
        self.enc_sw = 0.0  # encoder-path weight (1-s)^-p on the flow loss's target gradient, p = enc_sw (0 = off; predictor path unweighted)
        self.enc_sw_max = 20.0
        self.s_per_sample = False
        self.enc_s0 = False  # shared: encoder evaluated at s=0 only
        self.enc_zero = False  # shared: encoder = F(x=0, s=0 | c): no noise, so it can't shape F's x-pathway
        self.pred_mse = 0.0
        self.mse_detach = False
        self.mse_uncert = False
        self.path_grad = False  # stop-grad ablation (x-prediction loss, gradient through the path point too)
        self.pred_loss = "x"  # shared+pred_indep: "x" (x-pred FM, sg path) or "v" (velocity FM, grads both sides)
        self.encoder = spt.backbone.utils.vit_hf("tiny", patch_size=14, image_size=img, pretrained=False,
                                                 use_mask_token=False)
        # pred_direct: no deterministic predictor at all -- the flow network is the whole dynamics model
        self.predictor = None if pred_direct else ARPredictor(
            num_frames=H, input_dim=D, hidden_dim=D, output_dim=D, depth=6, heads=16, mlp_dim=2048, dim_head=64,
            dropout=0.1, emb_dropout=0.0)
        self.action_encoder = Embedder(input_dim=FS * A, emb_dim=D)
        # activation checkpointing: keeps LeWM's true batch (SIGReg is a batch statistic) on a 4 GB GPU. It recomputes
        # the encoder's forward pass in the backward pass, so turn it off (--no_grad_ckpt) wherever memory allows.
        if grad_ckpt:
            self.encoder.gradient_checkpointing_enable()
        # LeWM's projections are always present; "fm" adds a flow head that generates the latent from noise,
        # conditioned on the (BatchNorm-normalised) LeWM projection.
        self.projector = MLP(D, 2048, D, norm_fn=nn.BatchNorm1d)
        self.pred_proj = None if pred_direct else MLP(D, 2048, D, norm_fn=nn.BatchNorm1d)
        self.enc_flow = Head(D, D) if enc in ("fm", "shared") else None
        self.pred_flow = Head(D, D) if pred == "fm" else None
        if enc == "shared":
            # ONE flow net F(x_s, s | cond), no mode input: the encoder conditions it on the frame's projection,
            # the predictor (LeWM's action-conditioned transformer on top of the encoder outputs) on its output.
            # share=False (control): a second copy with identical architecture but independent weights
            self.pred_flow = self.enc_flow if share else Head(D, D)
            self.pred_kind = "fm"

    def tokens(self, img):  # ViT last hidden state (N, 1 + patches, D)
        if img.shape[-1] != self.img:  # e.g. OGBench 64 px frames -> LeWM's 112 px input
            img = F.interpolate(img, size=(self.img, self.img), mode="bilinear", align_corners=False)
        return self.encoder(img, interpolate_pos_encoding=True).last_hidden_state

    def cls(self, img):
        return self.tokens(img)[:, 0]

    def enc_inputs(self, img):  # -> conditioning vector c (N, D), context tokens (N, P, D) or None
        h = self.tokens(img)
        return self.projector(h[:, 0]), (h[:, 1:] if self.xattn else None)

    def encode(self, img, noise=None):
        c, ctx = self.enc_inputs(img)
        if self.enc_kind == "det":
            return c
        if self.enc_zero:  # deterministic encoder: F's answer with no partial sample (x = 0) at s = 0
            return self.enc_flow(torch.zeros(len(c), self.D, device=c.device, dtype=c.dtype),
                                 torch.zeros(len(c), device=c.device), c, ctx)
        if noise is None:
            noise = torch.randn(len(c), self.D, device=c.device)
        return self.enc_flow.sample(c, noise.to(c.dtype), self.K_enc, ctx)

    def hist_in(self, z, tau=None, noise=None):
        """History latents as the predictor sees them. Diffusion forcing: tau_j * z_j + (1 - tau_j) * eta_j
        + E(tau_j); tau (B, T) per-frame signal levels (default: the fixed inference level tau_ctx)."""
        if not self.df:
            return z
        if tau is None:
            tau = torch.full(z.shape[:2], self.tau_ctx, device=z.device)
        if noise is None:
            noise = torch.randn_like(z)
        t = tau[..., None].to(z.dtype)
        e = self.tau_emb(temb(tau.flatten()).to(z.dtype)).view(*tau.shape, -1)
        return t * z + (1 - t) * noise + e

    def ctx_tokens(self, z, act):  # context tokens for the predictor's cross-attention
        if self.separate_actions or getattr(self, "act_ada", False):
            return torch.cat([z, self.action_encoder(act).to(z.dtype)], -1)
        if self.epic:  # [latent, action embedding]: the action conditions its token instead of being added
            return torch.cat([z, self.action_encoder(act).to(z.dtype)], -1)
        return z + self.action_encoder(act).to(z.dtype) if self.pred_direct else z

    def pred_cond(self, z, act):  # z (B, T, D) predictor-input history, act (B, T, A) -> (B, T, D)
        if self.pred_direct:  # condition the flow directly on the action taken at each position
            return self.action_encoder(act)
        c = self.predictor(z, self.action_encoder(act))
        return self.pred_proj(c.flatten(0, 1)).view_as(c)

    def predict(self, z, act, noise=None):
        zin = self.hist_in(z)
        c = self.pred_cond(zin, act)
        B, T, _ = c.shape
        c = c.reshape(B * T, -1)
        if self.pred_kind == "det":
            out = c
        else:
            if noise is None:
                noise = torch.randn(B * T, self.D, device=c.device)
            noise = noise.reshape(B * T, -1).to(c.dtype)
            ctx, mask = hist_ctx(self.ctx_tokens(zin, act), self.H) if self.xattn else (None, None)
            if self.df and self.hg_w > 0:
                # history guidance: x_hat = x_hat(h) + w (x_hat(h) - x_hat(noisier h)), at every Euler step
                zlo = self.hist_in(z, torch.full(z.shape[:2], self.hg_tau, device=z.device))
                c2 = self.pred_cond(zlo, act).reshape(B * T, -1)
                ctx2, _ = hist_ctx(zlo) if self.xattn else (None, None)
                x = noise
                for i in range(self.K_pred):
                    s = i / self.K_pred
                    sv = torch.full((len(x),), s, device=x.device)
                    x1 = self.pred_flow(x, sv, c, ctx, mask)
                    x2 = self.pred_flow(x, sv, c2, ctx2, mask)
                    xh = x1 + self.hg_w * (x1 - x2)
                    x = x + (xh - x) / (1.0 - s) * (1.0 / self.K_pred)
                out = x
            else:
                out = self.pred_flow.sample(c, noise, self.K_pred, ctx, mask)
        return out.view(B, T, -1)


def train_loss_shared(model, img, act, sigreg, lam, B, T):
    """Single-pass losses on the flow (no unrolled sampling). One noise draw eta and one flow time s are shared
    by the whole batch, so differences between latents come only from the frames (noise passthrough can't
    satisfy SIGReg). Path point per frame: x_s = (1-s) eta + s sg(F(eta, 0 | c)) (the encoder's own s=0
    latent). Encoder output u = F(x_s, s | c) for every frame; SIGReg on all of them (the predictor's inputs and
    its targets); predictor: c_pred = LeWM predictor(u history, actions), u_hat = F(x_s(next), s | c_pred),
    MSE(u_hat, u_next) with gradient into the target (LeWM)."""
    D, H = model.D, model.H
    F_, Fp = model.enc_flow, model.pred_flow  # the same module unless share=False
    c, ectx = model.enc_inputs(img)  # (B*T, D), patch tokens (B*T, P, D) or None
    eta = torch.zeros(len(c), D, device=c.device, dtype=c.dtype) if model.enc_zero else \
        torch.randn(1, D, device=c.device, dtype=c.dtype).expand(len(c), D)
    if model.enc_s0:  # encoder = F at s=0 only (x = shared noise): F's s>0 behaviour is shaped by the predictor
        s = torch.zeros((), device=c.device)
        sv = s.expand(len(c))
    elif model.s_per_sample:  # one s per window (all its frames), various s within the batch
        s = torch.rand(B, 1, 1, device=c.device).expand(B, T, 1).reshape(B * T, 1)
        sv = s[:, 0]
    else:
        s = torch.rand((), device=c.device)
        sv = s.expand(len(c))
    if model.enc_kind == "det":  # plain LeWM encoder (ViT -> CLS -> BN projector); only the predictor is a flow
        z0 = c
        model_enc_plain = True
    else:
        z0 = F_(eta, torch.zeros_like(sv), c, ectx)
        model_enc_plain = False
    if model_enc_plain:
        xs, u = eta, c.view(B, T, D)
    elif model.enc_s0:
        xs, u = eta, z0.view(B, T, D)
    else:
        xs = (1 - s) * eta + s * z0.detach()
        u = F_(xs, sv, c, ectx).view(B, T, D)
    hist = u[:, :H]
    if model.df:  # independent per-frame signal levels, U(df_tau_min, 1)
        lo = model.df_tau_min
        hist = model.hist_in(hist, lo + (1 - lo) * torch.rand(B, H, device=c.device))
    pctx, pmask = hist_ctx(model.ctx_tokens(hist, act[:, :H])) if model.xattn else (None, None)
    cp = model.pred_cond(hist, act[:, :H]).reshape(B * H, D)
    tgt = u[:, 1:H + 1].reshape(B * H, D)
    if model.pred_indep:
        # predictor = standard conditional flow on the next latent: its own per-sample noise and time
        sp = torch.rand(B * H, device=c.device)
        ep = torch.randn_like(tgt)
        if model.epic:
            # EpicWorldModel FM loss (Eqs. 4-5): the network outputs the velocity, target v = z1 - z0 (z1 = next
            # latent, z0 = noise), tau ~ U(0, 1). Joint training: gradient into the encoder through the target
            # velocity; path point uses sg(z1) (unspecified in the paper; our stability choice, as for our models)
            xp = (1 - sp)[:, None] * ep + sp[:, None] * tgt.detach()
            vh = Fp(xp, sp, cp, pctx, pmask)
            pred = (vh.float() - (tgt.float() - ep.float())).pow(2).mean()
        elif model.pred_loss == "v":
            # rectified-flow velocity loss, gradient into the target through BOTH the target velocity and the
            # path point (no stop-grad anywhere); x-prediction net, v_hat = (x_hat - x_s)/(1 - s), 1-s >= 0.05
            xp = (1 - sp)[:, None] * ep + sp[:, None] * tgt
            uh = Fp(xp, sp, cp, pctx, pmask)
            vh = (uh.float() - xp.float()) / (1 - sp).clamp(min=0.05)[:, None]
            pred = (vh - (tgt.float() - ep.float())).pow(2).mean()
        elif model.pred_loss == "vsg":
            # R1 control: the same velocity loss, but otherwise as the recipe -- noise levels from --s_dist and a
            # stop-gradient path point (gradient into the encoder only through the target velocity)
            if model.s_dist.startswith("logn"):
                sp = torch.sigmoid(torch.randn(B * H, device=c.device) + float(model.s_dist.split(":")[1]))
            xp = (1 - sp)[:, None] * ep + sp[:, None] * tgt.detach()
            uh = Fp(xp, sp, cp, pctx, pmask)
            vh = (uh.float() - xp.float()) / (1 - sp).clamp(min=0.05)[:, None]
            pred = (vh - (tgt.float() - ep.float())).pow(2).mean()
        elif model.pred_loss == "xg":
            # same flow loss in x-prediction form (uniform weight over s), gradient into the target through both
            # the regression target and the (non-detached) path point
            xp = (1 - sp)[:, None] * ep + sp[:, None] * tgt
            uh = Fp(xp, sp, cp, pctx, pmask)
        elif model.shortcut:
            # shortcut forcing: d in {1/8, 1/4, 1/2, 1}, s on the d-grid. Smallest d: flow loss (x-pred, gradient
            # into the target); larger d: one d-step must match two d/2-steps (stop-grad), velocity space,
            # weighted (1-s)^2 (Dreamer 4, eq. 7)
            # Frans et al. 2024: 3/4 of the batch is plain flow matching (finest step, continuous s ~ U(0,1)),
            # 1/4 self-consistency with d in {1/4, 1/2, 1} on the d-grid; bootstrap targets from an EMA copy of F
            levels = torch.tensor([1 / 4, 1 / 2, 1.0], device=c.device)
            fine = torch.rand(B * H, device=c.device) < 0.75
            dd = torch.where(fine, torch.full((B * H,), Fp.d_min, device=c.device),
                             levels[torch.randint(0, 3, (B * H,), device=c.device)])
            s_grid = torch.floor(torch.rand(B * H, device=c.device) / dd) * dd
            s_fine = (torch.sigmoid(torch.randn(B * H, device=c.device) + float(model.s_dist.split(":")[1]))
                      if model.s_dist.startswith("logn") else torch.rand(B * H, device=c.device))
            sp = torch.where(fine, s_fine, s_grid)
            xp = (1 - sp)[:, None] * ep + sp[:, None] * tgt.detach()
            uh = Fp(xp, sp, cp, pctx, pmask, dd)
            Ft = getattr(model, "ema_flow", None) or Fp
            with torch.no_grad():
                h2 = dd / 2
                cpd = cp.detach()
                pcd = None if pctx is None else pctx.detach()
                b1 = (Ft(xp, sp, cpd, pcd, pmask, h2).float() - xp.float()) / (1 - sp)[:, None]
                x2 = xp.float() + b1 * h2[:, None]
                s2 = sp + h2
                b2 = (Ft(x2.to(xp.dtype), s2, cpd, pcd, pmask, h2).float() - x2) / (1 - s2)[:, None]
                vt = (b1 + b2) / 2
            # the self-consistency term only teaches F larger steps: its conditioning is stop-gradded, so it never
            # shapes the representation (encoder / predictor layers), as with Dreamer 4's frozen tokenizer
            ub = Fp(xp, sp, cp.detach(), None if pctx is None else pctx.detach(), pmask, dd)
            vh = (ub.float() - xp.float()) / (1 - sp)[:, None]
            l_fine = (uh.float() - tgt.float()).pow(2).mean(-1)
            l_boot = ((1 - sp)[:, None] ** 2 * (vh - vt).pow(2)).mean(-1)
            sc_loss = torch.where(fine, l_fine, l_boot).mean()
        else:
            if model.s_dist.startswith("logn"):  # logit-normal noise-level sampling (SD3), mean < 0 = more mass near s=0
                sp = torch.sigmoid(torch.randn(B * H, device=c.device) + float(model.s_dist.split(":")[1]))
            if model.s0_frac > 0:  # point mass at s=0 (pure noise): the first Euler step / one-pass mean gets its own share
                sp = torch.where(torch.rand(B * H, device=c.device) < model.s0_frac, torch.zeros_like(sp), sp)
            # path_grad (stop-grad ablation): gradient also flows into the target through the path point x_s
            xp = (1 - sp)[:, None] * ep + sp[:, None] * (tgt if model.path_grad else tgt.detach())
            if model.flow_u:  # REC: beta-NLL with learned u(s, context), no lambda, u floored
                uh, ulog = Fp(xp, sp, cp, pctx, pmask, return_u=True)
                ulog = ulog.float().clamp(min=-5.0)
                if model.flow_beta_enc is None:  # one beta for every gradient path (original REC)
                    per = torch.exp(-ulog) * (uh.float() - tgt.float()).pow(2).mean(-1) + ulog
                    if model.flow_beta > 0:
                        per = per * torch.exp(ulog).detach() ** model.flow_beta
                else:
                    # per-path beta: the predictor (and u) get beta = flow_beta through err_p (target detached); the encoder's
                    # target gets beta = flow_beta_enc through err_e (prediction and u detached). beta=1 on the predictor =
                    # unweighted density learning (no transition attenuated -> branching); beta<1 on the target = the
                    # encoder is not pulled toward unpredictable next states (Kendall & Gal attenuation, on the representation)
                    wu = torch.exp(ulog).detach()
                    err_p = (uh.float() - tgt.detach().float()).pow(2).mean(-1)
                    err_e = (uh.detach().float() - tgt.float()).pow(2).mean(-1)
                    per = wu ** model.flow_beta * (torch.exp(-ulog) * err_p + ulog) + wu ** (model.flow_beta_enc - 1) * err_e
                rec_loss = per.mean()
            else:
                if model.separate_actions:
                    # Recency slot 0 is newest. Remove a contiguous visual suffix, leaving at least one real frame.
                    # Draw in both arms so the ablation leaves the other random streams aligned.
                    draws = torch.rand(B * H, 2, device=c.device)
                    max_hidden = (pmask.sum(1) - 1).clamp_min(0)
                    hidden = ((draws[:, 0] * max_hidden).long() + 1).minimum(max_hidden)
                    hidden = hidden * (draws[:, 1] < model.history_mask_prob)
                    visual_keep = torch.arange(H, device=c.device)[None, :] >= hidden[:, None]
                    uh = Fp(xp, sp, cp, pctx, pmask, visual_keep=visual_keep)
                else:
                    uh = Fp(xp, sp, cp, pctx, pmask)
                if model.enc_sw:
                    # encoder-path noise-level weight: with x-prediction the residual z' - x_hat(s) shrinks ~ (1 - s), since
                    # x_s already carries a fraction s of the answer, so high-s samples barely pull the encoder. Weighting
                    # the target path by 1/(1 - s) equalises the target gradient across s (1/(1 - s)^2 would equalise the
                    # loss value = velocity loss, unbounded gradient, R1). The predictor keeps the plain loss (target
                    # detached), so its fit at s ~ 0 (the planning pass) is unchanged.
                    # general form w = (1 - s)^-p, capped (p = 1: equal gradient; p = 2: equal loss value = velocity weight)
                    w = (1 - sp).clamp(min=1e-3).pow(-model.enc_sw).clamp(max=model.enc_sw_max)
                    err_p = (uh.float() - tgt.detach().float()).pow(2).mean(-1)
                    err_e = (uh.detach().float() - tgt.float()).pow(2).mean(-1)
                    enc_sw_loss = (err_p + w * err_e).mean()
    else:
        uh = Fp(xs.view(B, T, D)[:, 1:H + 1].reshape(B * H, D), sv[:B * H], cp, pctx, pmask)
    if model.pred_indep and model.shortcut:
        pred = sc_loss
    elif model.pred_indep and model.flow_u and model.pred_loss == "x" and not model.epic:
        pred = rec_loss
    elif model.pred_indep and model.enc_sw and model.pred_loss == "x" and not model.epic:
        pred = enc_sw_loss
    elif not (model.pred_indep and (model.pred_loss in ("v", "vsg") or model.epic)):
        pred = (uh.float() - tgt.float()).pow(2).mean()
        if getattr(model, "stash_residual", False):  # lambda_theory.py: the prediction loss split over directions
            model.stash_out = (uh.detach().float(), tgt.detach().float())
    if model.pred_mse > 0:
        # LeWM's prediction MSE on the predictor's mean output (the shared flow at s=0 from pure noise), no
        # stop-grad on either side
        u0 = Fp(torch.randn_like(tgt), torch.zeros(B * H, device=c.device), cp, pctx, pmask)
        if model.mse_detach:
            # detached MSE: the predictor's mean prediction is a fixed target for the ENCODER only -- keeps the
            # "make latents predictable" pressure on the representation, without pulling F toward the mean
            u0 = u0.detach()
        per = (u0.float() - tgt.float()).pow(2).mean(-1)  # (B*H,)
        if model.mse_uncert:
            # uncertainty-aware: full pull where the predictor is confident (two samples agree), little where the
            # future branches (samples disagree) -- don't merge genuinely different outcomes in latent space
            with torch.no_grad():
                a = Fp.sample(cp, torch.randn_like(tgt), 2, pctx, pmask).float()
                b = Fp.sample(cp, torch.randn_like(tgt), 2, pctx, pmask).float()
                spread = (a - b).pow(2).mean(-1)
                w = 1.0 / (1.0 + spread / spread.median().clamp_min(1e-8))
            per = per * w
        pred = pred + model.pred_mse * per.mean()
    sr = sigreg(u.float().transpose(0, 1))
    # flow consistency: F's x-prediction anywhere on the path must be the path's endpoint (the latent at this
    # noise draw), otherwise F is not a flow and Euler sampling is meaningless. Zero at s=0, same pass as u.
    cons = (u.float().view(-1, D) - z0.detach().float()).pow(2).mean()
    if model.enc_s0 and model.enc_fm_w > 0:
        # predictor-style encoder flow loss: fresh per-sample noise and s, path toward the frame's own latent
        # (stop-grad), F(x_s, s | c, patches) -> sg(u)
        tg = z0.detach()
        se = torch.rand(len(tg), device=c.device)
        xe = (1 - se)[:, None] * torch.randn_like(tg) + se[:, None] * tg
        cons = (F_(xe, se, c, ectx).float() - tg.float()).pow(2).mean()
    return pred + lam * sr + model.enc_fm_w * cons, pred, sr, u


def train_loss(model, img, act, sigreg, lam, B, T):
    if model.enc_kind == "shared" or (model.enc_kind == "det" and model.xattn):
        return train_loss_shared(model, img, act, sigreg, lam, B, T)
    D, H = model.D, model.H
    z = model.encode(img).view(B, T, D)  # encoder noise: independent per frame
    c = model.pred_cond(z[:, :H], act[:, :H]).reshape(B * H, D)
    tgt = z[:, 1:H + 1].reshape(B * H, D)  # LeWM: target with gradient
    if model.pred_kind == "det":
        zh = c
    else:
        s = torch.rand(B * H, device=img.device)
        eta = torch.randn_like(tgt)
        xs = (1 - s)[:, None] * eta + s[:, None] * tgt.detach()
        zh = model.pred_flow(xs, s, c)
    pred = (zh.float() - tgt.float()).pow(2).mean()
    sr = sigreg(z.float().transpose(0, 1))
    return pred + lam * sr, pred, sr, z


# ----------------------------------------------------------------------------- eval
def make_data(kind, H):
    if kind in ("antmaze", "pointmaze", "teleport"):
        from ogb_data import OGBData, NAMES
        return OGBData(H, NAMES[kind])
    if kind == "lewm_pusht":  # LeWM's own Push-T data, split and loader order at 224 px (lewm_data.py)
        from lewm_data import LeWMPushT
        return LeWMPushT(H)
    if kind == "lewm_teleport":  # OGBench point-maze teleport, 64 px frames -> 112 px, LeWM pipeline (teleport_data.py)
        from teleport_data import LeWMTeleport
        return LeWMTeleport(H)
    return Data(H)


@torch.no_grad()
def recalib_bn(model, data, dev, n_batches=16, bs=128):
    """Precise BN: recompute BatchNorm running stats with the final weights (train-mode forward, no grad).
    The EMA stats lag the drifting pre-BN features by several std, which corrupts every eval-mode latent."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
    # only the BatchNorm layers in train mode: with model.train() the LeWM predictor's dropout (0.1) was active during
    # recalibration, which made the BN statistics random per run and biased (found 2026-11-28; flow heads unaffected)
    was_training = model.training
    model.eval()
    for m in bns:
        m.train()
    rng = np.random.RandomState(123)
    for _ in range(n_batches):
        pix, act, _ = data.get(rng.choice(data.train_starts, bs, replace=False), P=model.H)
        img = to_img(pix.flatten(0, 1), dev, size=model.img)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode(img).view(bs, model.H + 1, -1)
            model.pred_cond(model.hist_in(z[:, :model.H]), act[:, :model.H].to(dev))
    for m in bns:
        m.momentum = 0.1
    model.train()  # same end state as before the fix (callers set eval themselves)


def angle_probe_metrics(predicted, target, mean, scale):
    pred_angles, target_angles = (torch.atan2(*((state[:, 4:6] * scale + mean).unbind(-1)))
                                  for state in (predicted, target))
    delta = pred_angles - target_angles
    error = torch.rad2deg(torch.atan2(delta.sin(), delta.cos()).abs())
    return {"mae_deg": float(error.mean()), "within_20_deg": float((error < 20).float().mean())}


@torch.no_grad()
def evaluate(model, data, dev, n_val=1024, n_probe=6144, R=5):
    recalib_bn(model, data, dev)
    model.eval()
    H, D = model.H, model.D
    g = torch.Generator(device=dev)

    def enc(pix_flat, seed):
        g.manual_seed(seed)
        out = []
        for i in range(0, len(pix_flat), 256):
            x = to_img(pix_flat[i:i + 256], dev, size=model.img)
            n = torch.randn(len(x), D, device=dev, generator=g)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(model.encode(x, n).float())
        return torch.cat(out)

    rs = np.random.RandomState(0)
    ps = rs.choice(data.train_starts, n_probe, replace=False)
    pix, _, st = data.get(ps, P=0)
    Wp = ridge_fit(enc(pix[:, 0], 1), st[:, 0].to(dev))
    groups = getattr(data, "groups", GROUPS)
    gr2 = lambda pred, y: {k: float(r2(pred, y)[i].mean()) for k, i in groups.items()}
    res = {}
    R = min(R, int(np.diff(np.r_[0, np.flatnonzero(np.diff(data.ep_idx)) + 1, len(data.ep_idx)]).max() - 1) // FS - (H - 1))  # fit in an episode
    L = H - 1 + R
    ep = data.ep_idx
    end = data.val_starts + FS * L  # the window must stay inside the data and inside one episode
    ok = data.val_starts[(end < len(ep)) & (ep[np.minimum(end, len(ep) - 1)] == ep[data.val_starts])]
    vs = np.random.RandomState(3).choice(ok, min(n_val, len(ok)), replace=False)
    pix, act, st = data.get(vs, P=L)
    act, st = act.to(dev), st.to(dev)
    B = len(vs)
    z = enc(pix.flatten(0, 1), 2).view(B, L + 1, D)
    z_alt = enc(pix[:, H - 1], 9)
    zc = z[:, H - 1]
    tv = float(((zc - zc.mean(0)) ** 2).sum(1).mean())
    decoded = ridge_pred(Wp, zc)
    res["probe"] = gr2(decoded, st[:, H - 1])
    report_angles = model.separate_actions and "angle" in groups
    if report_angles:
        angle_mean = torch.as_tensor(data.state_mean[4:6], device=dev)
        angle_scale = torch.as_tensor(data.state_scale[4:6], device=dev)
        res["angle_probe"] = angle_probe_metrics(decoded, st[:, H - 1], angle_mean, angle_scale)
    res["effrank"] = eff_rank(zc)
    res["enc_noise"] = float(((zc - z_alt) ** 2).sum(1).mean() / 2 / max(tv, 1e-12))
    perm = torch.from_numpy(np.random.RandomState(1).permutation(B)).to(dev)
    gp = torch.Generator(device=dev)
    ro = {}
    for name in ("true", "shufA", "shufCtx"):
        gp.manual_seed(5)
        win = z[:, :H].clone()
        if name == "shufCtx":
            win = win[perm]
        for k in range(R):
            a = act[:, k:k + H].clone()
            if name == "shufA":
                a[:, -1] = a[perm, -1]
            nz = torch.randn(B, H, D, device=dev, generator=gp)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zh = model.predict(win, a, nz).float()[:, -1]
            win = torch.cat([win[:, 1:], zh[:, None]], 1)
            tgt = z[:, H + k]
            err = float(((zh - tgt) ** 2).mean())
            key = f"h{k + 1}"
            if name == "true":
                predicted = ridge_pred(Wp, zh)
                ro[key] = {"copy_ratio": err / float(((zc - tgt) ** 2).mean()),
                           "probe_pred": gr2(predicted, st[:, H + k]),
                           "probe_copy": gr2(ridge_pred(Wp, zc), st[:, H + k]), "err": err}
                if report_angles:
                    ro[key]["angle_pred"] = angle_probe_metrics(predicted, st[:, H + k], angle_mean, angle_scale)
            else:
                ro[key][f"{name}_ratio"] = err / ro[key]["err"]
                if name == "shufA":
                    ro[key]["probe_shufA"] = gr2(ridge_pred(Wp, zh), st[:, H + k])
    res["rollout"] = ro
    # Energy score of the 1-step predictive distribution (proper scoring rule; a deterministic predictor is a
    # point mass, so ES = E||x - y||). ES = E||X - y|| - 1/2 E||X - X'||, with M samples; reported relative to the
    # copy baseline E||z_t - y||. Lower is better; it rewards calibrated spread, not just a good mean.
    M, tgt = 8, z[:, H]
    gp.manual_seed(11)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xs = torch.stack([model.predict(z[:, :H], act[:, :H], torch.randn(B, H, D, device=dev, generator=gp))
                          .float()[:, -1] for _ in range(M)])  # (M, B, D)
    t1 = (xs - tgt).norm(dim=-1).mean()
    t2 = (xs[:, None] - xs[None]).norm(dim=-1).sum((0, 1)).mean() / (M * (M - 1))
    res["es_ratio"] = float((t1 - 0.5 * t2) / (zc - tgt).norm(dim=-1).mean())
    # MSE of the predictive mean (average of the M samples) vs copy: the fair comparison with LeWM's point output
    res["mean_cr"] = float((xs.mean(0) - tgt).pow(2).sum(-1).mean() / (zc - tgt).pow(2).sum(-1).mean())
    res["spread"] = float(t2)
    model.train()
    return res


_VAL_STARTS = {}


@torch.no_grad()
def val_loss(model, data, sigreg, lam, bs, T, dev, seed, n_batches=8):
    """Training objective on fixed validation windows (same forward pass as training, train-mode BatchNorm, no
    gradient). The flow noise is drawn from a fixed seed and the global RNG state is restored afterwards, so the
    training run's random stream is unchanged."""
    key = id(data)
    if key not in _VAL_STARTS:
        _VAL_STARTS[key] = np.random.RandomState(7).choice(data.val_starts, n_batches * bs, replace=False)
    starts = _VAL_STARTS[key]
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(1234 + seed)
    tot = {"val_loss": 0.0, "val_pred": 0.0, "val_sigreg": 0.0}
    for i in range(n_batches):
        pix, act, _ = data.get(starts[i * bs:(i + 1) * bs], P=T - 1)
        img = to_img(pix.flatten(0, 1), dev, size=model.img)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, pred, sr, _ = train_loss(model, img, act.to(dev), sigreg, lam, bs, T)
        tot["val_loss"] += float(loss) / n_batches
        tot["val_pred"] += float(pred) / n_batches
        tot["val_sigreg"] += float(sr) / n_batches
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state(cuda_state)
    return tot


def summarize(r):
    p, ro = r["probe"], r["rollout"]
    g = list(p)
    s = "probe " + " ".join(f"{k} {v:.2f}" for k, v in p.items())
    s += f" | effrank {r['effrank']:.1f} encNoise {r['enc_noise']:.3f}"
    if "es_ratio" in r:
        s += f" | ES {r['es_ratio']:.3f} spread {r['spread']:.3f} meanCR {r.get('mean_cr', float('nan')):.2f}"
    ks = [k for k in ("h1", "h3", "h5") if k in ro]
    ks += [k for k in list(ro)[-1:] if k not in ks]  # shorter eval horizon (e.g. FS15 Push-T: h4)
    for k in ks:
        x = ro[k]
        s += (f" | {k}: cr {x['copy_ratio']:.2f} {g[0]}R2 {x['probe_pred'][g[0]]:.2f}(cp {x['probe_copy'][g[0]]:.2f}"
              f" shA {x['probe_shufA'][g[0]]:.2f}) {g[1]}R2 {x['probe_pred'][g[1]]:.2f}"
              f" aS {x['shufA_ratio']:.2f}x cS {x['shufCtx_ratio']:.2f}x")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pred_indep", action="store_true")
    ap.add_argument("--enc_zero", action="store_true", help="shared: encoder = F(x=0, s=0 | c), no noise")
    ap.add_argument("--enc_s0", action="store_true", help="shared: encoder = F(eta, 0 | c) only (use --K_enc 1)")
    ap.add_argument("--pred_direct", action="store_true", help="flow net is the dynamics model (no ARPredictor)")
    ap.add_argument("--flow_depth", type=int, default=4)
    ap.add_argument("--shortcut", action="store_true", help="shortcut forcing for the predictor flow (xattn or seq head)")
    ap.add_argument("--df", action="store_true", help="diffusion forcing on the predictor's history")
    ap.add_argument("--df_tau_min", type=float, default=0.0, help="df: history signal level ~ U(min, 1)")
    ap.add_argument("--tau_ctx", type=float, default=1.0, help="df: history signal level at inference")
    ap.add_argument("--unshared", action="store_true", help="shared arch control: independent predictor flow")
    ap.add_argument("--mse_uncert", action="store_true", help="weight MSE by predictor confidence (sample spread)")
    ap.add_argument("--mse_decay", default="none", choices=["none", "cos"], help="pred_mse schedule")
    ap.add_argument("--mse_detach", action="store_true", help="MSE gradient only into the encoder target")
    ap.add_argument("--pred_mse", type=float, default=0.0, help="shared: + MSE(F(eta,0|c_pred), u_next)")
    ap.add_argument("--pred_loss", default="x", choices=["x", "v", "vsg", "xg"])
    ap.add_argument("--path_grad", action="store_true", help="stop-grad ablation: no stop-gradient on the path point x_s (x loss, same s-sampling)")
    ap.add_argument("--flow_head", default="mlp", choices=["mlp", "ada", "xattn", "seq", "seq_action", "epic"])
    ap.add_argument("--history_mask_prob", type=float, default=0.0,
                    help="seq_action: probability of masking a nonempty suffix of visual history per target")
    ap.add_argument("--s_per_sample", action="store_true")
    ap.add_argument("--enc_fm", type=float, default=1.0, help="shared: flow-consistency weight")
    ap.add_argument("--enc", default="det", choices=["det", "fm", "shared"])
    ap.add_argument("--pred", default="det", choices=["det", "fm"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)  # LeWM
    ap.add_argument("--wd", type=float, default=1e-3)  # LeWM
    ap.add_argument("--lam", type=float, default=0.09)  # LeWM SIGReg weight
    ap.add_argument("--H", type=int, default=3)
    ap.add_argument("--K_enc", type=int, default=2)
    ap.add_argument("--K_pred", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--eval_at", default="", help="comma-separated extra evaluation steps (e.g. log-spaced)")
    ap.add_argument("--theory_eval", action="store_true",
                    help="at every evaluation also run lambda_theory.measure (spectrum, per-direction loss, SIGReg "
                         "decomposition, gradient signal/noise) -> theory.jsonl")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--data", default="pusht", choices=["pusht", "antmaze", "pointmaze", "teleport", "lewm_pusht", "lewm_teleport"])
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="> 0: train for this many epochs of the data's training split (overrides --steps)")
    ap.add_argument("--no_grad_ckpt", action="store_true", help="no activation checkpointing (faster, more memory)")
    ap.add_argument("--stop_after", type=int, default=0,
                    help="end training after this step (logged), keeping the schedule of --steps/--epochs; 0 = off")
    ap.add_argument("--compile", action="store_true", help="torch.compile the encoder and the predictor (in place)")
    ap.add_argument("--ckpt_every", type=int, default=0,
                    help="> 0: save a resumable checkpoint every N steps; a restarted run resumes from it")
    ap.add_argument("--snap_every", type=int, default=0,
                    help="> 0: also keep a weights-only snapshot <name>_step<N>.pt every N steps (for evaluation over "
                         "training; BN statistics are not recalibrated, evaluation scripts do that)")
    ap.add_argument("--val_every", type=int, default=0,
                    help="> 0: every N steps, training loss on fixed validation windows (val_loss, val_pred, val_sigreg in "
                         "log.jsonl); in-training evaluations are also saved to eval.jsonl")
    ap.add_argument("--sched", default="const", choices=["const", "cos"])  # cos: LeWM's 1% linear warmup + cosine
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sr_warmup", type=int, default=0, help="first N steps: SIGReg-only loss")
    ap.add_argument("--flow_u", action="store_true", help="REC: beta-NLL predictor loss with learned u(s, context)")
    ap.add_argument("--flow_beta", type=float, default=0.5)
    ap.add_argument("--enc_sw", type=float, default=0.0, help="weight the encoder-target gradient of the x-pred flow loss by (1-s)^-p (0 = off)")
    ap.add_argument("--enc_sw_max", type=float, default=20.0, help="cap on the --enc_sw weight")
    ap.add_argument("--flow_beta_enc", type=float, default=None, help="REC: beta on the encoder-target gradient path (default: = --flow_beta)")
    ap.add_argument("--s0_frac", type=float, default=0.0, help="fraction of predictor samples at exactly s=0")
    ap.add_argument("--u_detach", action="store_true", help="REC: u head on stop-gradient predictor features")
    ap.add_argument("--seq_act_ada", action="store_true", help="seq head: each history token AdaLN-conditioned on its own action (LeWM-style)")
    ap.add_argument("--act_lr_mult", type=float, default=1.0, help="lr multiplier for the action pathway (action encoder + flow cond MLP)")
    ap.add_argument("--s_dist", default="uniform", help="predictor noise-level sampling: uniform | logn:<mean>")
    ap.add_argument("--sigreg_proj", type=int, default=1024,
                    help="random projections per SIGReg call (LeWM: 1024); more = less gradient noise, same expectation")
    args = ap.parse_args()
    if not 0 <= args.history_mask_prob <= 1:
        ap.error("--history_mask_prob must be between zero and one")
    if args.history_mask_prob and (args.flow_head != "seq_action" or args.H < 2 or not args.pred_indep
                                   or args.pred_loss != "x" or args.flow_u or args.shortcut):
        ap.error("visual masking requires seq_action, history >= 2, and independent x-prediction")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    if float(os.environ.get("FMJEPA_PREALLOC_GB", 0)) > 0:
        # reserve working memory in the caching allocator at once (split later for real tensors), so a VRAM holder
        # started at the beginning of a packed job cannot take what this run still needs while it compiles
        _r = torch.empty(int(float(os.environ["FMJEPA_PREALLOC_GB"]) * 2 ** 30), dtype=torch.uint8, device=dev)
        del _r
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    data = make_data(args.data, args.H)  # windows of H+1 frames, H actions
    if args.epochs > 0:
        args.steps = int(round(args.epochs * data.steps_per_epoch(args.bs)))
        print(f"{args.epochs} epochs x {data.steps_per_epoch(args.bs)} steps = {args.steps} steps", flush=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    model = LeWMFM(args.enc, args.pred, H=args.H, K_enc=args.K_enc, K_pred=args.K_pred,
                   A=getattr(data, "A", 2), head=args.flow_head, share=not args.unshared, df=args.df,
                   shortcut=args.shortcut, pred_direct=args.pred_direct, flow_depth=args.flow_depth,
                   img=getattr(data, "img", 112), grad_ckpt=not args.no_grad_ckpt).to(dev)
    model.tau_ctx, model.df_tau_min = args.tau_ctx, args.df_tau_min
    model.history_mask_prob = args.history_mask_prob
    model.enc_fm_w = args.enc_fm
    model.pred_indep, model.s_per_sample = args.pred_indep, args.s_per_sample
    model.flow_u, model.flow_beta, model.s_dist, model.s0_frac = args.flow_u, args.flow_beta, args.s_dist, args.s0_frac
    model.flow_beta_enc = args.flow_beta_enc
    model.enc_sw, model.enc_sw_max = args.enc_sw, args.enc_sw_max
    if hasattr(model.pred_flow, "u_head"):
        model.pred_flow.u_detach = args.u_detach
    model.enc_s0, model.enc_zero = args.enc_s0 or args.enc_zero, args.enc_zero
    model.pred_loss = args.pred_loss
    model.path_grad = args.path_grad
    if args.shortcut:  # EMA copy of the predictor flow, kept out of the state dict (not a registered submodule)
        ema = copy.deepcopy(model.pred_flow).requires_grad_(False).eval()
        object.__setattr__(model, "ema_flow", ema)
    model.pred_mse = args.pred_mse
    model.mse_detach = args.mse_detach
    model.mse_uncert = args.mse_uncert
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    sigreg = SIGReg(knots=17, num_proj=args.sigreg_proj).to(dev)
    model.act_ada = args.seq_act_ada
    if args.act_lr_mult != 1.0:
        act_names = [n for n, _ in model.named_parameters() if n.startswith("action_encoder.") or n.startswith("pred_flow.cond.")]
        act_p = [p for n, p in model.named_parameters() if n in act_names]
        rest = [p for n, p in model.named_parameters() if n not in act_names]
        print(f"act_lr_mult {args.act_lr_mult}: {len(act_p)} action-pathway tensors", flush=True)
        groups = [{"params": rest}, {"params": act_p, "lr": args.lr * args.act_lr_mult}]
    else:
        groups = model.parameters()
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd, fused=True)
    if args.sched == "cos":
        wu = max(1, args.steps // 100)
        f = lambda i: (i + 1) / wu if i < wu else 0.5 * (1 + math.cos(math.pi * (i - wu) / max(1, args.steps - wu)))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, f)
    else:
        sch = None
    if args.compile:  # in place (nn.Module.compile), so state_dict keys are unchanged
        model.encoder.compile()
        for m in (model.predictor, model.pred_flow):
            if m is not None:
                m.compile()
    start_it, resume = 0, CKPT / f"{args.name}.resume.pt"
    if args.ckpt_every > 0 and resume.exists():
        rs = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(rs["model"])
        opt.load_state_dict(rs["opt"])
        if sch is not None:
            sch.load_state_dict(rs["sch"])
        torch.set_rng_state(rs["rng_cpu"])
        torch.cuda.set_rng_state(rs["rng_cuda"])
        start_it = rs["it"]
        print(f"resumed from {resume} at step {start_it}", flush=True)
    log = open(out / "log.jsonl", "a" if start_it else "w")
    eval_at = {int(x) for x in args.eval_at.split(",") if x.strip()}

    def theory_log(step):
        import lambda_theory
        try:
            th = lambda_theory.measure(model, data, dev, sigreg, args.lam, args.bs, args.H + 1, train_loss, recalib_bn)
        except Exception as e:  # a measurement must never stop the training run
            th = {"error": repr(e)}
            model.stash_residual = False
            model.train()
        with open(out / "theory.jsonl", "a") as ft:
            ft.write(json.dumps({"it": step, **th}) + "\n")
        if "error" in th:
            print(f"it {step} theory measurement failed: {th['error']}", flush=True)
        else:
            print(f"it {step} theory: PR {th['participation_ratio']:.1f} active {th['n_active']} mu {th['mu_k_median']:.3f} "
                  f"(pred {th['mu_pred']:.3f}) lam_wf {th['lam_wf']:.3f} SIGReg real {th['sigreg_real']:.3f} "
                  f"gaussC {th['sigreg_gauss_same_cov']:.3f} gaussI {th['sigreg_gauss_identity']:.3f} | grad pred "
                  f"{th['grad']['pred_rms']:.3g} sigreg noise {th['grad']['sigreg_noise']:.3g}", flush=True)
    try:
        it_data = data.loader(args.bs, args.seed, skip=start_it)
    except TypeError:  # loaders without resume support (112 px caches)
        it_data = data.loader(args.bs, args.seed)
    T = args.H + 1
    t0 = time.time()
    t_win, it_win = time.time(), start_it
    for it in range(start_it, args.steps):
        if args.stop_after and it > args.stop_after:  # a short run on the full run's learning-rate schedule
            break
        if args.mse_decay == "cos":  # strong predictive pull early (what to encode), none late (keeps branches)
            model.pred_mse = args.pred_mse * 0.5 * (1 + math.cos(math.pi * it / args.steps))
        pix, act = next(it_data)
        img = to_img(pix.flatten(0, 1), dev, size=model.img)
        act = act.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, pred, sr, z = train_loss(model, img, act, sigreg, args.lam, args.bs, T)
            if it < args.sr_warmup:  # SIGReg-only warm-up: spread the latents before any prediction loss
                loss = args.lam * sr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # LeWM
        opt.step()
        if sch is not None:
            sch.step()
        if getattr(model, "ema_flow", None) is not None:  # shortcut bootstrap targets (EMA 0.999, Frans et al.)
            with torch.no_grad():
                for pe, pm in zip(model.ema_flow.parameters(), model.pred_flow.parameters()):
                    pe.lerp_(pm, 1 - 0.999)
        if it % 100 == 0 or it == args.steps - 1:
            now = time.time()
            rec = {"it": it, "loss": loss.item(), "pred": pred.item(), "sigreg": sr.item(), "gn": float(gn),
                   "z_std": float(z.detach().float().std((0, 1)).mean()), "sec": now - t0,
                   "steps_per_s": (it - it_win) / max(now - t_win, 1e-9),
                   "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            t_win, it_win = now, it
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if it % 1000 == 0:
                print(f"it {it} loss {rec['loss']:.4f} pred {rec['pred']:.4f} sigreg {rec['sigreg']:.3f} "
                      f"{rec['steps_per_s']:.2f} it/s mem {rec['max_mem_gb']:.1f} GB", flush=True)
        if args.ckpt_every > 0 and (it + 1) % args.ckpt_every == 0 and it + 1 < args.steps:
            CKPT.mkdir(parents=True, exist_ok=True)
            tmp = resume.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sch": sch.state_dict() if sch is not None else None, "it": it + 1,
                        "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                        "args": vars(args)}, tmp)
            os.replace(tmp, resume)
        if args.snap_every > 0 and (it + 1) % args.snap_every == 0 and it + 1 < args.steps:
            CKPT.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "args": vars(args), "it": it + 1}, CKPT / f"{args.name}_step{it + 1}.pt")
        if args.val_every > 0 and (it + 1) % args.val_every == 0:
            vrec = {"it": it, **val_loss(model, data, sigreg, args.lam, args.bs, T, dev, args.seed)}
            log.write(json.dumps(vrec) + "\n")
            log.flush()
        if ((it + 1) % args.eval_every == 0 or it + 1 in eval_at) and it + 1 < args.steps:
            ev = evaluate(model, data, dev)
            with open(out / "eval.jsonl", "a") as fe:
                fe.write(json.dumps({"it": it + 1, **ev}) + "\n")
            print(f"it {it + 1} " + summarize(ev), flush=True)
            if args.theory_eval:
                theory_log(it + 1)
    res = evaluate(model, data, dev)  # recalibrates BN stats in place, so the saved model carries them
    if args.save:
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args)}, CKPT / f"{args.name}.pt")
        resume.unlink(missing_ok=True)
    res["train_sec"] = time.time() - t0
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print("FINAL " + summarize(res), flush=True)
    if args.theory_eval:  # after the checkpoint is saved (the loss pass moves the BN running statistics)
        theory_log(min(it + 1, args.steps))


if __name__ == "__main__":
    main()
