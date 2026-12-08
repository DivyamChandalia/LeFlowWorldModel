"""OGBench pointmaze-teleport pixels (fmjepa/render_teleport_h5.py) for lewm_fm.py, with LeWM's own data pipeline.

Same construction as lewm_data.LeWMPushT (which stays unchanged): stable-worldmodel's HDF5 dataset with num_steps = H + 1
frames at frameskip 5, actions z-scored with mean / unbiased std over non-NaN rows, NaN -> 0, and LeWM's 90/10 random
window split (spt.data.random_split, seed 3072) whose generator then shuffles the training loader. Frames are stored at
64 px and resized to 112 px on the GPU (train.to_img to model.img), as LeWM's train.py does with img_size=112, so both
arms use LeWM's ViT-tiny/14 encoder on 64 tokens. State = [x, y, vx, vy]; probe groups: position, velocity.
LOCAL_DATASET_DIR (LeWM's convention) points the reader at a local copy of the datasets folder, e.g. one staged in RAM.
"""
import os

import h5py
import hdf5plugin  # noqa: F401  (Blosc filter)
import numpy as np
import stable_pretraining as spt
import torch

from lewm_data import FS, SPLIT_SEED, TRAIN_SPLIT, ActionNorm, LeWMPushT, StridedHDF5Dataset


class LeWMTeleport(LeWMPushT):
    """Row-level interface and loader inherited from LeWMPushT (get, loader, steps_per_epoch)."""
    groups = {"pos": [0, 1], "vel": [2, 3]}
    img = 112
    A = 2

    def __init__(self, H, name=None, workers=None):  # noqa: super().__init__ not called on purpose
        # FMJEPA_TELEPORT_DATA picks the file: pointmaze_teleport_train (OGBench's per-step actions, FMJEPA_FS=5) or
        # pointmaze_teleport_ar5_train (action repeat 5, one row per decision, FMJEPA_FS=1)
        name = name or os.environ.get("FMJEPA_TELEPORT_DATA", "pointmaze_teleport_train")
        self.H = H
        self.workers = int(os.environ.get("FMJEPA_WORKERS", 6)) if workers is None else workers
        self.ds = StridedHDF5Dataset(name, frameskip=FS, num_steps=H + 1, keys_to_load=["pixels", "action"],
                                     keys_to_cache=["action"], cache_dir=os.environ.get("LOCAL_DATASET_DIR"))
        act = torch.from_numpy(np.asarray(self.ds.get_col_data("action"), dtype=np.float32))
        self.A = int(act.shape[1])  # stored action width: 2 per env step (FS = 5) or 10 = 5 held steps (FS = 1); FS * A = 10
        ok = act[~torch.isnan(act).any(dim=1)]
        self.act_mean, self.act_std = ok.mean(0, keepdim=True).clone(), ok.std(0, keepdim=True).clone()
        self.ds.transform = ActionNorm(self.act_mean, self.act_std)
        self.gen = torch.Generator().manual_seed(SPLIT_SEED)
        self.train_set, self.val_set = spt.data.random_split(self.ds, lengths=[TRAIN_SPLIT, 1 - TRAIN_SPLIT],
                                                             generator=self.gen)
        clip = np.asarray(self.ds.clip_indices, dtype=np.int64)
        rows = np.asarray(self.ds.offsets, dtype=np.int64)[clip[:, 0]] + clip[:, 1]
        self.train_starts = np.sort(rows[np.asarray(self.train_set.indices)])
        self.val_starts = np.sort(rows[np.asarray(self.val_set.indices)])
        with h5py.File(self.ds.h5_path, "r") as f:
            self.ep_idx = f["episode_idx"][:]
            st = f["state"][:].astype(np.float32)  # x, y, vx, vy
        self.act_rows = torch.nan_to_num((act - self.act_mean) / self.act_std, 0.0).numpy()
        self.state_mean, self.state_scale = st.mean(0), st.std(0) + 1e-6
        self.state = ((st - self.state_mean) / self.state_scale).astype(np.float32)
        self._f = None
