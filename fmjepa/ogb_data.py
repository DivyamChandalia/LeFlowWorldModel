"""OGBench visual dataset (visual-antmaze, or vpointmaze.py's visual pointmaze) with the same interface as train.Data (get / loader / train_starts / val_starts / ep_idx).

Cache produced by prep_ogbench.py. Probe state: ant xy position ("xy") and torso orientation quaternion ("ori").
Pixels are stored at native 64 px; the model upsamples to its input size on the GPU.
"""
import queue
import threading
from pathlib import Path

import numpy as np
import torch

from train import FS


NAMES = {"antmaze": "visual-antmaze-giant-navigate-v0", "pointmaze": "visual-pointmaze-giant-navigate-v0",
         "teleport": "visual-pointmaze-teleport-navigate-v0"}


class OGBData:
    def __init__(self, P, name="visual-antmaze-giant-navigate-v0"):
        self.P = P
        cache = Path.home() / f".stable_worldmodel/fmjepa_cache_{name}"
        meta = np.load(cache / "meta.npz")
        self.pix = np.load(cache / "pixels.npy", mmap_mode="r")
        act = meta["action"].astype(np.float32)
        self.act_mu, self.act_sd = act.mean(0), act.std(0) + 1e-6
        self.act = (act - self.act_mu) / self.act_sd
        self.A = act.shape[1]
        if meta["qpos"].shape[1] > 2:  # ant: xy + torso quaternion
            st = np.concatenate([meta["qpos"][:, :2], meta["qpos"][:, 3:7]], 1).astype(np.float32)
            self.groups = {"xy": [0, 1], "ori": [2, 3, 4, 5]}
        else:  # point: xy (+ velocity, which a single frame can't show; probes it from the latent)
            st = np.concatenate([meta["qpos"], meta["qvel"]], 1).astype(np.float32)
            self.groups = {"xy": [0, 1], "vel": [2, 3]}
        self.state = (st - st.mean(0)) / (st.std(0) + 1e-6)
        self.ep_idx = meta["ep_idx"]
        self.ep_offset, self.ep_len, self.is_val = meta["ep_offset"], meta["ep_len"], meta["is_val"]
        self.qpos, self.qvel = meta["qpos"], meta["qvel"]
        tr, va = [], []
        for o, L, v in zip(self.ep_offset, self.ep_len, self.is_val):
            last = o + L - 1 - FS * P
            if last >= o:
                (va if v else tr).append(np.arange(o, last + 1))
        self.train_starts, self.val_starts = np.concatenate(tr), np.concatenate(va)

    def get(self, starts, P=None):
        P = self.P if P is None else P
        fidx = starts[:, None] + FS * np.arange(P + 1)[None]
        flat = fidx.reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        pix = torch.from_numpy(np.ascontiguousarray(self.pix[uniq]))[torch.from_numpy(inv)]
        pix = pix.view(len(starts), P + 1, *self.pix.shape[1:])
        # action chunk for transition k: the FS env actions taken between frame k and frame k+1
        aidx = starts[:, None, None] + FS * np.arange(P)[None, :, None] + np.arange(FS)[None, None]
        act = torch.from_numpy(self.act[aidx].reshape(len(starts), P, FS * self.A))
        return pix, act, torch.from_numpy(self.state[fidx])

    def loader(self, B, seed):
        q = queue.Queue(maxsize=4)
        rng = np.random.RandomState(seed)

        def work():
            while True:
                s = rng.choice(self.train_starts, B, replace=False)
                pix, act, _ = self.get(s)
                q.put((pix.pin_memory(), act.pin_memory()))

        threading.Thread(target=work, daemon=True).start()
        while True:
            yield q.get()
