"""What the agent sees in imagination: a pixel decoder on each frozen encoder, and the imagination GIFs with the real
and the imagined camera view under each model's maze (the user, 2026-12-08: "train a decoder head on the frozen encoders
and then add that below the maze to show what the agent sees in imagination"; "for flow models we should pick the
imagination closest to the real ball"; "show 1 only"; "train this on a 2080ti").

decoder  one per encoder of fmjepa/teleport_gif.py's models (LeWM TA5_lewm_lam0.13, seq-flow / DF seq-flow
         TA5_*_lam0.16): latent (192) -> 64x64 RGB frame, a small convolutional decoder (linear to 4x4x256, four
         upsample + conv stages) trained with L1 + MSE on N_DEC training frames encoded by the frozen encoder (frames
         read in 8 evenly spaced contiguous blocks of the training file, training windows only); held-out error on
         N_VAL validation frames, against predicting the mean frame. The corrected models (_ftdA) keep their encoder
         frozen; the job checks that their latents match the offline encoder's (else trains their own decoder).
views    the clips, actions and rollouts of fmjepa/teleport_gif.py (same rule, seeds, M = 8 samples at K = 4, LeWM's
         single prediction), now keeping the imagined latents. The real view is the episode replayed in the simulator and
         rendered as the training frames; the imagined view decodes the model's latent at each decision. For a flow
         model the shown sample is the one whose probe-decoded path is closest to the true path (mean distance over the
         clip); it is ringed in the maze.
outputs  paper/figs/v2/teleport/imagination_view{,_ft}.gif (offline / corrected, the README's is _ft),
         decoder_check.png (held-out frames and their reconstructions), OUT/view.json (decoder metrics, chosen samples),
         decoders in $FMJEPA_CKPT/decoder_<spec>.pt.
SMOKE=1: tiny sizes, outputs under OUT.
usage: teleport_view.py OUT"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("AC_COMPILE", "0")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import probe_eval_teleport as pe  # noqa: E402
import teleport_ac as ac  # noqa: E402
import teleport_drift as td  # noqa: E402
import teleport_env as te  # noqa: E402
import teleport_gif as tg  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from train import to_img  # noqa: E402

REPO = ROOT.parent
DEV, AMP, H, SMOKE = ac.DEV, ac.AMP, ac.H, ac.SMOKE
N_DEC = 8 * (1000 if SMOKE else 37500)
N_VAL = 200 if SMOKE else 2000
STEPS = 200 if SMOKE else 25000
BS, LR = 256, 1e-3
CKPT = Path(os.environ.get("FMJEPA_CKPT", Path.home() / ".stable_worldmodel/fmjepa_ckpt"))


class Decoder(nn.Module):
    def __init__(self, d, w=256):
        super().__init__()
        self.fc = nn.Linear(d, w * 16)
        ch = (w, 256, 128, 64, 32)  # 4 -> 8 -> 16 -> 32 -> 64 px
        layers = []
        for ci, co in zip(ch[:-1], ch[1:]):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co),
                       nn.SiLU(), nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.SiLU()]
        self.net = nn.Sequential(*layers)
        self.out = nn.Conv2d(ch[-1], 3, 3, padding=1)
        self.w = w

    def forward(self, z):
        return torch.sigmoid(self.out(self.net(self.fc(z).view(-1, self.w, 4, 4))))


def read_frames(data):
    """training frames (8 evenly spaced contiguous blocks, training windows only) and validation frames, uint8"""
    px = data._h5()["pixels"]
    n, L = px.shape[0], N_DEC // 8
    keep = np.zeros(n, bool)
    keep[data.train_starts] = True
    tr = []
    for o in np.linspace(0, n - L, 8).astype(int):
        tr.append(px[o:o + L][keep[o:o + L]])
    vrows = data.val_starts[np.linspace(0, len(data.val_starts) - 1, N_VAL).astype(int)]
    va = np.stack([px[int(r)] for r in vrows])
    return np.concatenate(tr), va


@torch.no_grad()
def encode(wm, frames, bs=1024):
    out = []
    for i in range(0, len(frames), bs):
        fr = torch.from_numpy(frames[i:i + bs]).to(DEV).permute(0, 3, 1, 2)
        with torch.autocast(**AMP):
            out.append(wm.encode(to_img(fr, DEV, size=112)).float())
    return torch.cat(out)


def train_decoder(name, z, frames, zv, fv):
    torch.manual_seed(0)
    dec = Decoder(z.shape[1]).to(DEV)
    opt = torch.optim.AdamW(dec.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(s, STEPS) / STEPS)))
    fr = torch.from_numpy(frames)
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    for s in range(STEPS):
        idx = torch.randint(len(z), (BS,), generator=g)
        tgt = fr[idx].to(DEV).permute(0, 3, 1, 2).float() / 255
        pred = dec(z[idx.to(DEV)])
        loss = F.l1_loss(pred, tgt) + F.mse_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if s % 2500 == 0 or s == STEPS - 1:
            print(f"[decoder {name}] step {s} loss {loss.item():.4f} | {time.time() - t0:.0f}s", flush=True)
    dec.eval()
    with torch.no_grad():
        tv = torch.from_numpy(fv).to(DEV).permute(0, 3, 1, 2).float() / 255
        rec = torch.cat([dec(zv[i:i + 512]) for i in range(0, len(zv), 512)])
        mse = F.mse_loss(rec, tv).item()
        mean_mse = F.mse_loss(tv.mean(0, keepdim=True).expand_as(tv), tv).item()
    m = {"train_frames": len(z), "steps": STEPS, "val_frames": len(zv), "val_mse": mse,
         "val_psnr": float(10 * np.log10(1 / mse)), "mean_frame_mse": mean_mse, "sec": time.time() - t0}
    print(f"[decoder {name}] held-out MSE {mse:.5f} (PSNR {m['val_psnr']:.1f} dB) vs mean frame {mean_mse:.5f}", flush=True)
    return dec, m, (rec[:8].permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)


@torch.no_grad()
def rollout(wm, probe, z0, A, n_s, T):
    """as teleport_gif.rollout, also returning the imagined latents: positions (n_s, T, 2), latents (n_s, T, D)"""
    zh = z0.repeat_interleave(n_s, 0)
    At = torch.from_numpy(A.astype(np.float32)).to(DEV).repeat_interleave(n_s, 0)
    gen = torch.Generator(device=DEV).manual_seed(tg.SEED)
    P, Z = [], []
    for h in range(T):
        noise = torch.randn(len(zh), H, zh.shape[-1], device=DEV, generator=gen)
        with torch.autocast(**AMP):
            zn = wm.step(zh, At[:, h:h + H], noise).float()
        P.append(probe(zn).cpu().numpy())
        Z.append(zn)
        zh = torch.cat([zh[:, 1:], zn[:, None]], 1)
    return np.stack(P, 1).astype(np.float64), torch.stack(Z, 1)


@torch.no_grad()
def decode(dec, z):
    return (dec(z).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)


def make_gif(clips, suf, models, path, INK, plt):
    """the three models side by side, each maze above its real and imagined camera view, one legend; the clips one
    after another, then the GIF loops (as teleport_gif.make_gif)"""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D
    hold, n = 15, len(clips)
    fig = plt.figure(figsize=(3.4 * len(models), 5.25))
    gs = fig.add_gridspec(2, len(models), height_ratios=[3.25, 1.45], left=0.01, right=0.99, top=0.95, bottom=0.12,
                          hspace=0.14, wspace=0.06)
    axm, axr, axi = [], [], []
    for k in range(len(models)):
        axm.append(fig.add_subplot(gs[0, k]))
        sub = gs[1, k].subgridspec(1, 2, wspace=0.05)
        axr.append(fig.add_subplot(sub[0]))
        axi.append(fig.add_subplot(sub[1]))
    st = {"ci": None, "ups": None}

    def show(ci):
        c = clips[ci]
        st["ups"] = []
        for k, (lab, _) in enumerate(models):
            a = axm[k]
            a.cla()
            Pg = c["samples"][suf][lab]
            up = tg.panel(a, c["maze"], tg.title(lab, suf, len(Pg)), tg.col_of(lab), Pg, tg.trpath(c), c["goal"], INK, plt)
            best = c["best"][suf][lab]
            Pb = np.concatenate([c["start"][None], Pg[best]], 0)
            ring, = a.plot([], [], "o", ms=11, mfc="none", mec=tg.col_of(lab), mew=1.8, zorder=8)
            views = []
            for ax_, im, ttl, col in ((axr[k], c["real"], "real view", INK),
                                      (axi[k], c["views"][suf][lab], "imagined view", tg.col_of(lab))):
                ax_.cla()
                h_ = ax_.imshow(im[0], interpolation="bilinear")
                ax_.set_xticks([])
                ax_.set_yticks([])
                ax_.grid(False)
                for sp in ax_.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(col)
                    sp.set_linewidth(1.5 if col != INK else 0.8)
                ax_.set_title(ttl, fontsize=7.5, color=col, pad=2)
                views.append((h_, im))
            st["ups"].append((up, ring, Pb, views))
        st["ci"] = ci
    show(0)
    tg.legend(fig, INK, 7, fs=6.3, open_exit=True)
    fig.legend([Line2D([], [], color="#888", marker="o", ms=7, mfc="none", mew=1.6, ls="")],
               ["the sample shown below (flow models: the one closest to the true path)"], loc="lower center",
               fontsize=6.3, bbox_to_anchor=(0.5, 0.068), frameon=False, handletextpad=0.4)
    txt = fig.text(0.5, 0.985, "", ha="center", va="top", fontsize=8, color=INK)
    seq = [(ci, min(f, len(c["truth"]))) for ci, c in enumerate(clips) for f in range(len(c["truth"]) + 1 + hold)]

    def frame(k):
        ci, t = seq[k]
        if st["ci"] != ci:
            show(ci)
        for up, ring, Pb, views in st["ups"]:
            up(t)
            ring.set_data([Pb[t, 0]], [Pb[t, 1]])
            for h_, im in views:
                h_.set_data(im[t])
        c = clips[ci]
        txt.set_text(f"task {c['task']} ({ci + 1}/{n}): OGBench oracle's actions, open loop, the same start frame for every "
                     f"model; views decoded from each model's latent: decision {t} / {len(c['truth'])}")
        return []
    FuncAnimation(fig, frame, frames=len(seq), blit=False).save(str(path), writer=PillowWriter(fps=10), dpi=100)
    plt.close(fig)


def check_figure(rows, path, plt):
    """held-out frames (top) and each decoder's reconstruction"""
    fig, ax = plt.subplots(len(rows), 8, figsize=(8 * 0.9, len(rows) * 0.95))
    for r, (lab, ims) in enumerate(rows):
        for j in range(8):
            ax[r, j].imshow(ims[j], interpolation="bilinear")
            ax[r, j].set_xticks([])
            ax[r, j].set_yticks([])
            ax[r, j].grid(False)
        ax[r, 0].set_ylabel(lab, fontsize=7, rotation=0, ha="right", va="center")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figs" if SMOKE else REPO / "paper/figs/v2/teleport"
    fig_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    clips = tg.find_clips()
    for i, c in enumerate(clips):
        c["real"], xy = te.render_episode(c["task"], c["seed"], c["acts"])
        assert len(c["real"]) == len(c["truth"]) + 1 and np.allclose(xy[1:], c["truth"], atol=1e-3), (c["task"], len(c["real"]))
        c["samples"], c["views"], c["best"] = ({suf: {} for suf in tg.SETS} for _ in range(3))
        print(f"clip {i + 1}: task {c['task']} seed {c['seed']}, {len(c['truth'])} decisions, real frames rendered", flush=True)
    data = LeWMTeleport(H, workers=0)
    tr_px = data._h5()["pixels"]
    with h5py.File(data.ds.h5_path, "r") as f:
        tr_xy = f["state"][:, :2].astype(np.float64)
    fit_rows = np.sort(np.random.default_rng(0).choice(data.train_starts, ac.N_FIT, replace=False))  # as teleport_gif
    Yfit = torch.from_numpy(tr_xy[fit_rows]).to(DEV)
    mu, sd = data.act_mean.numpy()[0], data.act_std.numpy()[0]
    a_zero = (np.zeros(10) - mu) / sd
    frames, vframes = read_frames(data)
    print(f"decoder data: {len(frames)} training frames, {len(vframes)} held-out frames | {time.time() - t0:.0f}s", flush=True)
    meta, check = {"decoders": {}, "clips": []}, [("real", vframes[:8])]
    decs = {}
    for suf, models in tg.SETS.items():
        for lab, spec in models:
            t1 = time.time()
            wm = ac.load_wm(spec, data)
            if lab != "LeWM":
                wm.m.K_pred = tg.K
            zv = encode(wm, vframes)
            base = spec.replace("_ftdA", "")
            if base in decs and (zv - decs[base][1]).abs().max().item() < 1e-3:
                dec = decs[base][0]  # the corrected model's frozen encoder: the offline model's decoder
                meta["decoders"][spec] = {"same_encoder_as": base, "max_latent_diff": (zv - decs[base][1]).abs().max().item()}
            else:
                z = encode(wm, frames)
                dec, m, rec = train_decoder(spec, z, frames, zv, vframes)
                meta["decoders"][spec] = m
                decs[spec] = (dec, zv)
                check.append((td.TITLE[lab], rec))
                torch.save({"decoder": dec.state_dict(), "d": z.shape[1], "spec": spec, "metrics": m},
                           CKPT / f"decoder_{spec.replace(':', '_')}.pt")
                del z
            krr = pe.KRR().fit(pe.encode_rows(wm, tr_px, fit_rows), Yfit, np.random.default_rng(1))
            probe = ac.FastProbe(krr)
            z0 = encode(wm, np.stack([c["real"][0] for c in clips]))
            for i, c in enumerate(clips):
                A = np.concatenate([np.repeat(a_zero[None], H - 1, 0),
                                    (np.tile(np.clip(c["acts"], -1, 1), (1, te.REPEAT)) - mu) / sd], 0)[None]
                P, Z = rollout(wm, probe, z0[i:i + 1, None].repeat(1, H, 1), A, 1 if lab == "LeWM" else tg.M,
                               len(c["truth"]))
                best = int(np.linalg.norm(P - c["truth"][None], axis=-1).mean(1).argmin())
                c["samples"][suf][lab], c["best"][suf][lab] = P, best
                c["views"][suf][lab] = decode(dec, torch.cat([z0[i:i + 1], Z[best]], 0))
                print(f"[{lab}{suf}] task {c['task']}: shown sample {best} of {len(P)}, its mean distance to the true "
                      f"path {np.linalg.norm(P[best] - c['truth'], axis=-1).mean():.2f}", flush=True)
            print(f"[{lab}{suf}] {spec} | {time.time() - t1:.0f}s", flush=True)
            del wm
            torch.cuda.empty_cache()
    plt, INK, _ = td.style()
    check_figure(check, fig_dir / "decoder_check.png", plt)
    for suf, models in tg.SETS.items():
        p = fig_dir / f"imagination_view{suf}.gif"
        make_gif(clips, suf, models, p, INK, plt)
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)
    meta["clips"] = [{"task": c["task"], "seed": c["seed"], "shown_sample": c["best"]} for c in clips]
    (out / "view.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
