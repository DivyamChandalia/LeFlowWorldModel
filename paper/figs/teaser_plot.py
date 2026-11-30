import os
"""Where do teleport predictions land? Plots probed (x, y) of predicted next states on the teleport maze, for windows whose
next step crosses a teleport (diag_teleport.py DUMP=... output).
Panels: (a) real landings (true next position) and the probe applied to the real next latent (probe accuracy);
(b) flow samples, valid (within R of an exit) vs invalid, colored by invalid category; (c) LeWM's single prediction.
usage: plot_tele_samples.py <flow.npz> [<lewm.npz>] -> runs/tele_samples.png"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

EX = np.array([[0.0, 20.0], [24.0, 0.0], [36.0, 20.0]])
TIN = np.array([[20.0, 12.0], [0.0, 16.0]])
R = 2.0
M = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1], [1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
              [1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
              [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])


def maze(ax, title):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.add_patch(Rectangle((j * 4 - 4 - 2, i * 4 - 4 - 2), 4, 4, color="#d9d9d9", lw=0))
    for k, (x, y) in enumerate(EX):
        ax.add_patch(Circle((x, y), R, fill=False, ec="#1b7837", lw=1.5))
        ax.text(x, y + 2.6, ["exit A", "exit B (sealed)", "exit C"][k], ha="center", fontsize=6, color="#1b7837", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.8))
    for x, y in TIN:
        ax.add_patch(Circle((x, y), 1.5, fill=False, ec="#762a83", lw=1.2, ls="--"))
    ax.set_xlim(-6, 42); ax.set_ylim(-6, 30); ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_title(title, fontsize=7.5); ax.set_xticks([]); ax.set_yticks([])


def classify(P, PRE):
    dex = np.linalg.norm(P[:, None] - EX[None], axis=-1).min(-1)
    dpre = np.linalg.norm(P - PRE, axis=-1)

    def segd(p, a, b):
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
        return np.linalg.norm(p - (a + t[:, None] * ab), axis=-1)
    dseg = np.min([segd(P, EX[i], EX[j]) for i in range(3) for j in range(i + 1, 3)], 0)
    ij = np.stack([np.round((P[:, 1] + 4) / 4), np.round((P[:, 0] + 4) / 4)], 1).astype(int)
    ij[:, 0] = ij[:, 0].clip(0, 8); ij[:, 1] = ij[:, 1].clip(0, 11)
    wall = M[ij[:, 0], ij[:, 1]] == 1
    cat = np.full(len(P), "valid", dtype=object)
    inv = dex >= R
    cat[inv & (dpre < R)] = "stayed (no jump)"
    r = inv & (dpre >= R)
    cat[r & (dseg < R)] = "between exits"
    cat[r & (dseg >= R) & wall] = "in wall"
    cat[r & (dseg >= R) & ~wall] = "elsewhere"
    return cat


COL = {"valid": "#1b7837", "stayed (no jump)": "#2166ac", "between exits": "#d6604d", "in wall": "#8c510a", "elsewhere": "#bf812d"}


def main():
    f = np.load(sys.argv[1])
    lw = np.load(sys.argv[2]) if len(sys.argv) > 2 else None
    n = 3 if lw is not None else 2
    fig, axs = plt.subplots(1, n, figsize=(2.4 * n, 2.75))
    jit = lambda a: a + np.random.RandomState(0).normal(0, .25, a.shape)
    maze(axs[0], "(a) real landings")
    axs[0].scatter(*jit(f["xy_true"]).T, s=3, c="#1b7837", alpha=.6, label="true next position")
    axs[0].scatter(*f["xy_true_probe"].T, s=2, c="k", marker="x", alpha=.5, label="probe(real next latent)")
    axs[0].scatter(*f["xy_pre"].T, s=2, c="#762a83", alpha=.4, label="position before teleport")
    axs[0].legend(fontsize=5.6, handletextpad=.2, borderpad=.3, labelspacing=.25, loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, frameon=False, columnspacing=.8)
    xy = f["xy"]
    P = xy.reshape(-1, 2)
    PRE = np.repeat(f["xy_pre"][None], xy.shape[0], 0).reshape(-1, 2)
    cat = classify(P, PRE)
    maze(axs[1], f"(b) seq-flow samples: valid {np.mean(cat == 'valid'):.2f}")
    for k, c in COL.items():
        m = cat == k
        if m.any():
            axs[1].scatter(*P[m].T, s=1.2, c=c, alpha=.35, label=f"{k} {m.mean():.2f}")
    axs[1].legend(fontsize=5.6, handletextpad=.2, borderpad=.3, labelspacing=.25, loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, frameon=False, columnspacing=.8, markerscale=3)
    if lw is not None:
        Q = lw["xy"].reshape(-1, 2)
        cq = classify(Q, lw["xy_pre"])
        maze(axs[2], f"(c) LeWM prediction: valid {np.mean(cq == 'valid'):.2f}")
        for k, c in COL.items():
            m = cq == k
            if m.any():
                axs[2].scatter(*Q[m].T, s=2.5, c=c, alpha=.5, label=f"{k} {m.mean():.2f}")
        axs[2].legend(fontsize=5.6, handletextpad=.2, borderpad=.3, labelspacing=.25, loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, frameon=False, columnspacing=.8, markerscale=2)
    fig.tight_layout()
    out = os.environ.get("OUT", "runs/tele_samples.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("saved", out)
    inv = cat != "valid"
    for k in COL:
        if k != "valid":
            print(f"flow invalid -> {k:18s} {np.sum(cat == k) / max(inv.sum(), 1):.2f}")


if __name__ == "__main__":
    main()
