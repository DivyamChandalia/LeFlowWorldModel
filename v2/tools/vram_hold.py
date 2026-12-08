"""Hold otherwise idle GPU memory with empty tensors so a packed job stays above Falcon's VRAM floor (H100/PRO6000: 75%).

Every POLL seconds it reads the GPU's used/total memory (nvidia-smi) and grows or shrinks its own 1 GiB blocks so that
total use sits at   target = min(FRAC * total, total - RESERVE)   with a 4 GiB band; it frees blocks first whenever
the free memory drops below RESERVE / 2, so training processes always keep headroom. RESERVE is larger during the
first WARMUP seconds (runs are still compiling and growing). The blocks are never touched, so this uses no compute.
The user approved this for the teleport final job (2026-12-06).
usage: vram_hold.py [FRAC=0.80] [RESERVE_GB=14] [WARMUP_RESERVE_GB=18] [WARMUP_S=600]
"""
import subprocess
import sys
import time

import torch

FRAC, RES, RES0, WARM = (float(a) for a in (sys.argv[1:] + ["0.80", "14", "18", "600"][len(sys.argv) - 1:])[:4])
POLL, GB = 5, 1024  # seconds, MiB per GiB
dev = int(torch.cuda.current_device())
blocks = []
t0 = time.time()
last = None


def mem():
    out = subprocess.run(["nvidia-smi", f"--id={dev}", "--query-gpu=memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    used, total = (float(x) for x in out.strip().split(","))
    return used, total


while True:
    try:
        used, total = mem()
    except Exception as e:  # nvidia-smi hiccup: keep what we hold
        print(f"nvidia-smi failed: {e}", flush=True)
        time.sleep(POLL)
        continue
    reserve = (RES0 if time.time() - t0 < WARM else RES) * GB
    target = min(FRAC * total, total - reserve)
    free = total - used
    if (free < reserve / 2 or used > target + 4 * GB) and blocks:
        n = min(len(blocks), int((used - target) // GB) + 1)
        del blocks[-n:]
        torch.cuda.empty_cache()
    elif used < target - 4 * GB:
        for _ in range(int((target - used) // GB)):
            try:
                blocks.append(torch.empty(GB * 2 ** 20, dtype=torch.uint8, device="cuda"))
            except RuntimeError:
                torch.cuda.empty_cache()
                break
    state = (len(blocks), round(used / total, 2))
    if state != last:
        print(f"{time.strftime('%H:%M:%S')} holding {len(blocks)} GiB | GPU used {used / GB:.1f}/{total / GB:.1f} GiB", flush=True)
        last = state
    time.sleep(POLL)
