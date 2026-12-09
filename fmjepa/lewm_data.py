"""LeWM's Push-T training data (HF quentinll/lewm-pusht) for lewm_fm.py, built with LeWM's own pipeline.

Mirrors external/le-wm/train.py (commit 8edfeb3) with config/train/data/pusht.yaml:
  * stable-worldmodel's HDF5 dataset with num_steps = H + 1 frames at frameskip 5: one window per (episode, start),
    span (H + 1) * 5 rows, frames every 5th row, actions = (H + 1) blocks of 5 raw actions;
  * action columns z-scored with mean / unbiased std over non-NaN rows (le-wm utils.get_column_normalizer), NaN -> 0
    afterwards (le-wm lejepa_forward);
  * the 90/10 split spt.data.random_split(dataset, [0.9, 0.1], generator=torch.Generator().manual_seed(3072)), and the
    same generator then shuffles the training loader (shuffle=True, drop_last=True), so the training windows and their
    order are LeWM's.
Pixels stay uint8 here and are ImageNet-normalised on the GPU (train.to_img), which equals LeWM's ToImage(ImageNet)
at 224 px. The file must be the re-chunked copy (rechunk_h5.py: one frame per chunk); StridedHDF5Dataset reads only
the frames a window uses, with the same output as stable-worldmodel's reader.

Also exposes the row-level interface lewm_fm.evaluate / recalib_bn use (get, train_starts, val_starts, ep_idx,
state, state_mean, state_scale, groups). Window starts are global row indices.
"""
import os

import h5py
import hdf5plugin  # noqa: F401  (Blosc filter)
import numpy as np
import stable_pretraining as spt
import torch
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

FS = int(os.environ.get("FMJEPA_FS", 5))  # rows per model step (as fmjepa/train.py); 1 for the decision-rate teleport
# data (pointmaze_teleport_ar5_*: one row = one held decision = 5 env steps, actions stored as (N, 10))
SPLIT_SEED = 3072  # le-wm config/train/lewm.yaml: seed
TRAIN_SPLIT = 0.9  # le-wm config/train/lewm.yaml: train_split


class StridedHDF5Dataset(HDF5Dataset):
    """HDF5Dataset whose windows read rows start, start + FS, ... directly (one read per frame) instead of all span
    rows followed by [::FS]. Same values; with one frame per chunk only the used frames are decompressed."""

    def _load_slice(self, ep_idx, start, end):
        self._open()
        g0, g1 = int(self.offsets[ep_idx] + start), int(self.offsets[ep_idx] + end)
        steps = {}
        for col in self._keys:
            if col == "action":
                data = (self._cache if col in self._cache else self.h5_file)[col][g0:g1]
            elif col in self._cache:
                data = self._cache[col][g0:g1:self.frameskip]
            else:  # one read per frame: an h5py strided slice is ~300x slower (38 ms vs 0.1 ms per frame)
                ds = self.h5_file[col]
                data = np.stack([ds[g] for g in range(g0, g1, self.frameskip)])
            t = torch.from_numpy(np.ascontiguousarray(data))
            if t.ndim == 4 and t.shape[-1] in (1, 3):
                t = t.permute(0, 3, 1, 2)
            steps[col] = t
        return self.transform(steps) if self.transform else steps


class ActionNorm:
    """le-wm ZScoreNormalizer on the action column, then nan_to_num(0) as in lejepa_forward. Picklable."""

    def __init__(self, mean, std):
        self.mean, self.std = mean, std

    def __call__(self, steps):
        steps["action"] = torch.nan_to_num(((steps["action"] - self.mean) / self.std).float(), 0.0)
        return steps


class LeWMPushT:
    groups = {"agent": [0, 1], "block": [2, 3], "angle": [4, 5]}
    img = 224
    A = 2

    def __init__(self, H, name="pusht_expert_train", workers=None):
        self.H = H
        self.workers = int(os.environ.get("FMJEPA_WORKERS", 6)) if workers is None else workers
        self.ds = StridedHDF5Dataset(name, frameskip=FS, num_steps=H + 1, keys_to_load=["pixels", "action"],
                                     keys_to_cache=["action"])
        act = torch.from_numpy(np.asarray(self.ds.get_col_data("action"), dtype=np.float32))
        ok = act[~torch.isnan(act).any(dim=1)]
        self.act_mean, self.act_std = ok.mean(0, keepdim=True).clone(), ok.std(0, keepdim=True).clone()
        self.ds.transform = ActionNorm(self.act_mean, self.act_std)
        self.gen = torch.Generator().manual_seed(SPLIT_SEED)
        self.train_set, self.val_set = spt.data.random_split(self.ds, lengths=[TRAIN_SPLIT, 1 - TRAIN_SPLIT],
                                                             generator=self.gen)
        # row-level views for evaluation / BN recalibration
        clip = np.asarray(self.ds.clip_indices, dtype=np.int64)
        rows = np.asarray(self.ds.offsets, dtype=np.int64)[clip[:, 0]] + clip[:, 1]
        self.train_starts = np.sort(rows[np.asarray(self.train_set.indices)])
        self.val_starts = np.sort(rows[np.asarray(self.val_set.indices)])
        with h5py.File(self.ds.h5_path, "r") as f:
            self.ep_idx = f["episode_idx"][:]
            st = f["state"][:].astype(np.float32)  # agent xy, block xy, block angle, agent velocity
        self.act_rows = torch.nan_to_num((act - self.act_mean) / self.act_std, 0.0).numpy()
        ang = st[:, 4]
        s6 = np.concatenate([st[:, :4], np.sin(ang)[:, None], np.cos(ang)[:, None]], 1)
        self.state_mean, self.state_scale = s6.mean(0), s6.std(0) + 1e-6
        self.state = ((s6 - self.state_mean) / self.state_scale).astype(np.float32)
        self._f = None

    def steps_per_epoch(self, B):
        return len(self.train_set) // B  # drop_last=True

    def loader(self, B, seed=None, skip=0):
        """LeWM's training loader. skip > 0 (resuming at step `skip`) reseeds the shuffle, so the order after a
        resume is no longer LeWM's."""
        gen = self.gen if skip == 0 else torch.Generator().manual_seed(SPLIT_SEED + skip)
        w = self.workers
        dl = torch.utils.data.DataLoader(self.train_set, batch_size=B, shuffle=True, drop_last=True, generator=gen,
                                         num_workers=w, persistent_workers=w > 0, prefetch_factor=3 if w > 0 else None,
                                         pin_memory=True)
        while True:
            for b in dl:
                yield b["pixels"], b["action"]

    def _h5(self):
        if self._f is None:
            self._f = h5py.File(self.ds.h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)
        return self._f

    def get(self, starts, P=None):
        """starts: global row indices -> pixels uint8 (B, P+1, 3, 224, 224), normalised action blocks (B, P, 10),
        normalised state (B, P+1, 6). Frames FS rows apart."""
        P = self.H if P is None else P
        starts = np.asarray(starts, dtype=np.int64)
        fidx = starts[:, None] + FS * np.arange(P + 1)[None]
        uniq, inv = np.unique(fidx.reshape(-1), return_inverse=True)
        px = self._h5()["pixels"]
        frames = torch.from_numpy(np.stack([px[int(i)] for i in uniq])).permute(0, 3, 1, 2)
        pix = frames[torch.from_numpy(inv)].reshape(len(starts), P + 1, *frames.shape[1:])
        aidx = starts[:, None, None] + FS * np.arange(P)[None, :, None] + np.arange(FS)[None, None]
        act = torch.from_numpy(self.act_rows[aidx].reshape(len(starts), P, FS * self.A))
        return pix, act, torch.from_numpy(self.state[fidx])
