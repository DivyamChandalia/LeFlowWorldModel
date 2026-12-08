"""Rewrite a stable-worldmodel HDF5 dataset with one frame per pixel chunk.

LeWM's Push-T file (HF quentinll/lewm-pusht) stores pixels in Blosc chunks of 100 frames, so every random training
window (4 frames, 16 rows apart at most) decompresses a whole 15 MB chunk and data loading, not the GPU, sets the
training speed. This copies every dataset unchanged and re-chunks `pixels` to (1, H, W, C) with the same codec
(Blosc lz4, level 5, byte shuffle), verifies a random sample of frames plus every non-pixel column against the
source, and only then replaces the destination. The data are identical; only the chunk layout changes.

usage: rechunk_h5.py SRC.h5 DST.h5 [--replace-src]
  --replace-src: after verification, delete SRC and move DST to SRC's name (DST must be in the same folder).
"""
import argparse
import os
import time

import h5py
import hdf5plugin
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--replace-src", action="store_true")
    ap.add_argument("--block", type=int, default=2000, help="frames copied per read (multiple of the source chunk)")
    ap.add_argument("--n-check", type=int, default=5000)
    args = ap.parse_args()
    tmp = args.dst + ".tmp"
    t0 = time.time()
    with h5py.File(args.src, "r") as fi, h5py.File(tmp, "w") as fo:
        fo.attrs.update(dict(fi.attrs))
        for k, d in fi.items():
            if k == "pixels":
                continue
            o = fo.create_dataset(k, data=d[()], chunks=d.chunks)
            o.attrs.update(dict(d.attrs))
        px = fi["pixels"]
        n = px.shape[0]
        out = fo.create_dataset("pixels", shape=px.shape, dtype=px.dtype, chunks=(1,) + px.shape[1:],
                                **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
        out.attrs.update(dict(px.attrs))
        for i in range(0, n, args.block):
            out[i:i + args.block] = px[i:i + args.block]
            if (i // args.block) % 100 == 0:
                el = time.time() - t0
                print(f"{i}/{n} frames  {el / 60:.1f} min  eta {el / max(i, 1) * (n - i) / 60:.1f} min", flush=True)
    print(f"copied in {(time.time() - t0) / 60:.1f} min; verifying", flush=True)
    rng = np.random.default_rng(0)
    with h5py.File(args.src, "r") as fi, h5py.File(tmp, "r") as fo:
        assert set(fi.keys()) == set(fo.keys()), (set(fi.keys()), set(fo.keys()))
        for k in fi:
            if k != "pixels":
                assert np.array_equal(fi[k][()], fo[k][()], equal_nan=fi[k].dtype.kind == "f"), k
        idx = np.sort(rng.choice(fi["pixels"].shape[0], args.n_check, replace=False))
        idx = np.unique(np.r_[idx, 0, fi["pixels"].shape[0] - 1])
        for i in idx:
            assert np.array_equal(fi["pixels"][i], fo["pixels"][i]), f"pixel mismatch at frame {i}"
        assert fo["pixels"].chunks[0] == 1
    print(f"verified {len(idx)} frames and all other columns", flush=True)
    if args.replace_src:
        assert os.path.dirname(os.path.abspath(args.dst)) == os.path.dirname(os.path.abspath(args.src))
        os.remove(args.src)
        os.replace(tmp, args.src)
        print(f"replaced {args.src} (source removed)", flush=True)
    else:
        os.replace(tmp, args.dst)
        print(f"wrote {args.dst}", flush=True)


if __name__ == "__main__":
    main()
