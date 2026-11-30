"""FM-encoder JEPA: the encoder is a flow-matching model that generates a frame's latent
from pure noise, conditioned on the frame; the predictor is the same network plus a few
extra action-conditioned layers, and flow matching runs end to end through all of them.

Layout (per layer l of the encoder trunk):
  patch stream  : plain ViT block over the frame's 64 patch tokens (frame-only, no noise/time)
  latent stream : AdaLN-zero block (cond = flow time + mode) over the noisy latent token(s);
                  attention keys/values = [patch features at layer l ; latent tokens (causal)]
Encoder head : x-prediction of the frame's own latent z (this is what SIGReg sees)
Predictor    : trunk (shared, identical weights) -> extra AdaLN blocks whose condition adds the
               action (chunk) embedding, attending to the final patch features -> x-pred of z_{t+k}
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def timestep_embedding(t, dim=256, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[..., None] * 1000.0 * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class Mlp(nn.Module):
    def __init__(self, dim, hidden, out=None):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, out or dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class PatchBlock(nn.Module):
    def __init__(self, W, heads, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(W)
        self.qkv = nn.Linear(W, 3 * W)
        self.proj = nn.Linear(W, W)
        self.n2 = nn.LayerNorm(W)
        self.mlp = Mlp(W, W * mlp_ratio)

    def forward(self, x):
        B, N, W = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, W)
        x = x + self.proj(o)
        return x + self.mlp(self.n2(x))


class LatentBlock(nn.Module):
    """AdaLN-zero block for latent tokens; attends to [ctx ; latent tokens (causal)]."""

    def __init__(self, W, heads, mlp_ratio=4, gate_init=0.0):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(W, elementwise_affine=False, eps=1e-6)
        self.nc = nn.LayerNorm(W)
        self.q = nn.Linear(W, W)
        self.kv = nn.Linear(W, 2 * W)
        self.kv_ctx = nn.Linear(W, 2 * W)
        self.proj = nn.Linear(W, W)
        self.n2 = nn.LayerNorm(W, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(W, W * mlp_ratio)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(W, 6 * W))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        with torch.no_grad():  # gate chunks (g1, g2) -> gate_init; 0 = DiT zero-init
            self.ada[-1].bias[2 * W:3 * W] = gate_init
            self.ada[-1].bias[5 * W:6 * W] = gate_init

    def forward(self, x, ctx, c):
        B, L, W = x.shape
        N = ctx.size(1)
        H, dh = self.heads, W // self.heads
        s1, c1, g1, s2, c2, g2 = self.ada(c).chunk(6, dim=-1)
        h = modulate(self.n1(x), s1, c1)
        q = self.q(h).view(B, L, H, dh).transpose(1, 2)
        k, v = self.kv(h).view(B, L, 2, H, dh).permute(2, 0, 3, 1, 4)
        kc, vc = self.kv_ctx(self.nc(ctx)).view(B, N, 2, H, dh).permute(2, 0, 3, 1, 4)
        k = torch.cat([kc, k], dim=2)
        v = torch.cat([vc, v], dim=2)
        mask = None
        if L > 1:
            causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
            mask = torch.cat([torch.ones(L, N, dtype=torch.bool, device=x.device), causal], dim=1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, L, W)
        x = x + g1 * self.proj(o)
        return x + g2 * self.mlp(modulate(self.n2(x), s2, c2))


class BNHead(nn.Module):
    """LeWM-style projector: LN -> Linear -> BatchNorm -> GELU -> Linear (BN over all tokens)."""

    def __init__(self, W, hidden, D):
        super().__init__()
        self.n = nn.LayerNorm(W)
        self.fc1 = nn.Linear(W, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, D)

    def forward(self, x):
        sh = x.shape
        h = self.fc1(self.n(x)).reshape(-1, self.fc1.out_features)
        h = F.gelu(self.bn(h.float()).to(h.dtype))
        return self.fc2(h).reshape(*sh[:-1], -1)


class FMJEPA(nn.Module):
    def __init__(self, D=192, W=192, depth_enc=8, depth_pred=4, heads=3, P=1, act_dim=10,
                 img=112, patch=14, head_hidden=1024, head="ln", gate_init=0.0, H=1, seq=False):
        super().__init__()
        self.seq = seq
        self.D, self.W, self.P, self.act_dim = D, W, P, act_dim
        n = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(3, W, patch, patch)
        self.patch_pos = nn.Parameter(torch.randn(1, n, W) * 0.02)
        self.patch_blocks = nn.ModuleList([PatchBlock(W, heads) for _ in range(depth_enc)])
        self.patch_norm = nn.LayerNorm(W)

        self.lat_in = nn.Linear(D, W)
        self.lat_pos = nn.Parameter(torch.randn(1, max(P, 1), W) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, W), nn.SiLU(), nn.Linear(W, W))
        self.mode_emb = nn.Embedding(2, W)  # 0 = encode own frame, 1 = predict future
        self.enc_blocks = nn.ModuleList([LatentBlock(W, heads, gate_init=gate_init) for _ in range(depth_enc)])
        mk = (lambda: BNHead(W, head_hidden, D)) if head == "bn" else \
            (lambda: nn.Sequential(nn.LayerNorm(W), Mlp(W, head_hidden, D)))
        # "bnz": LN heads (no batch stats inside the time-conditioned flow net); BN (affine-free)
        # only on the encoder's final ODE endpoint, whose distribution is the same in train and eval.
        self.z_bn = nn.BatchNorm1d(D, affine=False) if head == "bnz" else None
        self.enc_head = mk()

        # latent-only predictor context (pred_ctx="z"): 2 tokens per history latent, each history
        # latent after the first also gets the embedding of the action that led to it.
        self.H, self.n_per = H, 2
        self.z_ctx = nn.Sequential(nn.Linear(D, W), nn.GELU(), nn.Linear(W, self.n_per * W))
        self.z_ctx_pos = nn.Parameter(torch.randn(1, self.n_per * H, W) * 0.02)
        self.hist_act = nn.Linear(act_dim, W)
        self.act_mlp = nn.Sequential(nn.Linear(P * act_dim, W), nn.SiLU(), nn.Linear(W, W))
        self.pred_blocks = nn.ModuleList([LatentBlock(W, heads, gate_init=gate_init) for _ in range(depth_pred)])
        self.pred_head = mk()
        nn.init.normal_(self.mode_emb.weight, std=0.02)
        if seq:
            # Unified flow net (LeWM-style causal predictor, Dreamer-4-style diffusion forcing):
            # the SAME latent blocks are the encoder (1 token, cross-attends to its frame's patches,
            # learned null action) and the predictor (causal sequence of noisy frame latents, each
            # token conditioned on its own flow time + the action that led into it). No mode, no
            # extra predictor blocks.
            self.null_act = nn.Parameter(torch.zeros(1, W))
            self.act_emb = nn.Sequential(nn.Linear(act_dim, W), nn.SiLU(), nn.Linear(W, W))
            self.tpos = nn.Parameter(torch.randn(1, H + 1, W) * 0.02)
            self.seq_head = mk()

    # ---- frame conditioning (computed once per frame, shared by encoder & predictor) ----
    def frame_feats(self, pix):
        x = self.patch_embed(pix).flatten(2).transpose(1, 2) + self.patch_pos
        feats = []
        for b in self.patch_blocks:
            x = b(x)
            feats.append(x)
        feats[-1] = self.patch_norm(x)
        return feats

    def zctx_feats(self, zs, hist_act=None):
        """Latent-only predictor conditioning. zs: (B, H, D) history latents (oldest first);
        hist_act: (B, H-1, A) actions between them. Returns per-layer ctx list (B, n_per*H, W)."""
        if zs.dim() == 2:
            zs = zs[:, None]
        B, H, _ = zs.shape
        c = self.z_ctx(zs).view(B, H, self.n_per, self.W)
        if hist_act is not None and H > 1:
            c = torch.cat([c[:, :1], c[:, 1:] + self.hist_act(hist_act)[:, :, None]], dim=1)
        c = c.reshape(B, H * self.n_per, self.W) + self.z_ctx_pos[:, -H * self.n_per:]
        return [c] * len(self.enc_blocks)

    def _cond(self, s, mode):
        if self.seq:  # encoder pass: action slot holds the learned null action
            return self.t_mlp(timestep_embedding(s)) + self.null_act
        return self.t_mlp(timestep_embedding(s)) + self.mode_emb.weight[mode]

    def seq_net(self, xs, s_tok, a_in, base=None):
        """Causal predictor pass. xs: (B, L, D) frame latents at per-token signal levels s_tok (B, L);
        a_in: (B, L-1, A) action leading into tokens 1..L-1 (token 0 gets the null action).
        Returns x-predictions of the clean latents (B, L, D)."""
        B, L, _ = xs.shape
        h = self.lat_in(xs) + self.tpos[:, :L]
        c = self.t_mlp(timestep_embedding(s_tok.reshape(-1))).view(B, L, self.W)
        ac = self.null_act.expand(B, 1, self.W)
        if L > 1:
            ac = torch.cat([ac, self.act_emb(a_in)], 1)
        c = c + ac
        ctx = h.new_zeros(B, 0, self.W)
        for b in self.enc_blocks:  # LatentBlock self-attention is causal for L > 1
            h = b(h, ctx, c)
        out = self.seq_head(h)
        return out if base is None else out + base  # base_t = sg(clean z_{t-1}): residual prediction

    def predict_seq(self, hist, a_in, noise, K=4, tau_ctx=0.9, ctx_noise=None, resid=False):
        """hist: (B, h, D) clean history latents; a_in: (B, h, A) actions leading into tokens 1..h
        (the last one is the action applied at the current frame); noise: (B, 1, D).
        History is lightly corrupted to signal level tau_ctx as in training-time diffusion forcing."""
        B, h, D = hist.shape
        if ctx_noise is None:
            ctx_noise = torch.zeros_like(hist) if tau_ctx >= 1 else torch.randn_like(hist)
        ctx = tau_ctx * hist + (1 - tau_ctx) * ctx_noise
        st = torch.full((B, h), tau_ctx, device=hist.device)
        base = torch.cat([torch.zeros_like(hist[:, :1]), hist], 1) if resid else None
        x = noise
        for i in range(K):
            s = i / K
            out = self.seq_net(torch.cat([ctx, x.to(ctx.dtype)], 1),
                               torch.cat([st, torch.full((B, 1), s, device=hist.device)], 1), a_in, base)[:, -1:]
            x = x + (out - x) / (1.0 - s) * (1.0 / K)
        return self.normz(x)

    def trunk(self, x, s, feats, mode):
        """x: (B, L, D) noisy latent(s); s: (B,) flow time. Returns hidden (B, L, W)."""
        L = x.size(1)
        h = self.lat_in(x) + self.lat_pos[:, :L]
        c = self._cond(s, mode)[:, None, :]
        for l, b in enumerate(self.enc_blocks):
            h = b(h, feats[l], c)
        return h, c

    def enc_net(self, x, s, feats):
        h, _ = self.trunk(x, s, feats, mode=0)
        return self.enc_head(h), h

    def act_cond(self, act):
        """act: (B, P, A). Token k is conditioned on actions a_0..a_k (future ones zeroed)."""
        B, P, A = act.shape
        m = torch.ones(P, P, device=act.device).tril()  # (k, j): j <= k
        a = (m[None, :, :, None] * act[:, None, :, :]).reshape(B, P, P * A)
        if P < self.P:
            a = F.pad(a, (0, (self.P - P) * A))
        return self.act_mlp(a)

    def pred_net(self, x, s, feats, act, mode=1, base=None):
        """base: optional (B, P, D) current-frame latent; x-prediction becomes base + delta."""
        h, c = self.trunk(x, s, feats, mode=mode)
        trunk_h = h
        c2 = c + self.act_cond(act)
        for b in self.pred_blocks:
            h = b(h, feats[-1], c2)
        out = self.pred_head(h)
        return (out if base is None else base + out), trunk_h

    # ---- samplers (x-prediction Euler on the linear path x_s = (1-s) eps + s x) ----
    @staticmethod
    def _euler(net, noise, K):
        x = noise
        B = x.size(0)
        for i in range(K):
            s = i / K
            xhat = net(x, torch.full((B,), s, device=x.device))
            x = x + (xhat - x) / (1.0 - s) * (1.0 / K)
        return x

    z_norm = False  # project latents to the sphere of radius sqrt(D) (set by train.py)

    def normz(self, z):
        return F.normalize(z.float(), dim=-1).to(z.dtype) * math.sqrt(self.D) if self.z_norm else z

    def encode(self, feats, noise, K=1):
        z = self._euler(lambda x, s: self.enc_net(x, s, feats)[0], noise, K)
        if self.z_bn is not None:
            sh = z.shape
            z = self.z_bn(z.reshape(-1, sh[-1]).float()).to(z.dtype).reshape(sh)
        return self.normz(z)

    def predict(self, feats, act, noise, K=1, base=None):
        return self.normz(self._euler(lambda x, s: self.pred_net(x, s, feats, act, base=base)[0], noise, K))
