"""500-episode final checks of saved teleport actor-critics, on the CPU in float32 (the user, 2026-12-07: run the final
checks in a CPU-only job, "Cancel, checks in CPU job", after foosha's A6000 sat at ~0% GPU during them; earlier "use
fp32"). A check renders frames on the CPU and runs the policy on small batches, so a GPU job idles below Falcon's
utilisation floor; on the CPU there is no floor and no GPU is held.

For one saved policy (RUN_DIR/ac_UPD.pt, written by fmjepa/teleport_ac.py) this rebuilds what the check needs, exactly
as the training job built it but on the CPU and without encoding the whole training set:
  the frozen world model (spec and K from the checkpoint; BatchNorm recalibrated as in training),
  the position probe: KRR on the same N_FIT training rows (same seeds), refit on float32 CPU latents,
  the feature / action normalisers (all training positions, the data's action statistics),
  the actor and critic weights,
then runs teleport_ac.Trainer.evaluate unchanged: 100 episodes per task on OGBench's 5 tasks with the final seeds, plus
the imagined runs from the same start frames. Output: OUTDIR/eval_UPD.json (default OUTDIR = RUN_DIR), the training
job's format plus "device": "cpu-fp32".
usage (via teleport_ac_final_run.py): RUN_DIR UPD [OUTDIR] [--mid]   (--mid: a mid-training check, N_EP_MID episodes per
task with the mid-training seeds SEED_MID, as the training job's own checks)
env: AC_THREADS (torch threads, default 3), AC_WORKERS / AC_SLOTS (render workers / episodes per worker), SMOKE=1
(tiny sizes), FMJEPA_FS=1 FMJEPA_TELEPORT_DATA=pointmaze_teleport_ar5_train FMJEPA_CKPT STABLEWM_HOME."""
import json
import os
import sys
import time
from pathlib import Path

os.environ["AC_COMPILE"] = "0"  # no torch.compile on the CPU (read when teleport_ac is imported)
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import probe_eval_teleport as pe  # noqa: E402
import teleport_ac as ac  # noqa: E402
from teleport_data import LeWMTeleport  # noqa: E402
from teleport_env import VecEnv  # noqa: E402
from train import to_img  # noqa: E402

CPU_AMP = dict(device_type="cpu", enabled=False)  # float32 throughout
for mod in (ac, pe):
    mod.DEV, mod.AMP = "cpu", CPU_AMP


@torch.no_grad()
def encode_rows(wm, px, rows, bs=256):
    out = []
    for i in range(0, len(rows), bs):
        fr = torch.from_numpy(px[rows[i:i + bs]]).permute(0, 3, 1, 2)
        out.append(wm.encode(to_img(fr, "cpu", size=112)).float())
    return torch.cat(out)


class FinalCheck(ac.Trainer):
    def __init__(self, run_dir, upd, outdir):  # noqa: super().__init__ not called on purpose (no full-data encoding)
        t0 = time.time()
        ck = torch.load(run_dir / f"ac_{upd}.pt", map_location="cpu", weights_only=True)
        self.spec, self.K, self.arm = ck["spec"], ck["K"], ac.arm_of(ck["spec"])
        self.dir = outdir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vec = VecEnv(ac.WORKERS, ac.SLOTS)  # spawned before torch work; workers import numpy / mujoco only
        data = LeWMTeleport(ac.H, workers=0)
        self.wm = ac.load_wm(self.spec, data, self.K)
        with h5py.File(data.ds.h5_path, "r") as f:
            st = f["state"][:].astype(np.float32)
        n = len(st)
        self.XY = torch.from_numpy(st[:, :2])
        self.xy_mu, self.xy_sd = self.XY.mean(0), self.XY.std(0)
        self.a_mu, self.a_sd = data.act_mean, data.act_std
        self.a_zero = ((torch.zeros(1, 10) - self.a_mu) / self.a_sd)[0]
        fit = np.sort(np.random.default_rng(0).choice(np.intersect1d(data.train_starts, np.arange(n)), ac.N_FIT,
                                                      replace=False))  # the training job's probe rows
        zfit = encode_rows(self.wm, data._h5()["pixels"], fit)
        krr = pe.KRR().fit(zfit.double(), self.XY[torch.from_numpy(fit)].double(), np.random.default_rng(1))
        self.probe = ac.FastProbe(krr)
        self.D = zfit.shape[1]
        fd = 2 * self.D + 6
        self.actor, self.critic = ac.Actor(fd), ac.Net(fd, 1)
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
        self.actor.eval()
        self.critic.eval()
        self.gen = torch.Generator(device="cpu").manual_seed(0)
        self.ar3 = torch.arange(ac.H)
        print(f"[{self.arm} K {self.K}] {run_dir.name} @{upd}: ready in {time.time() - t0:.0f}s, probe c {krr.c} "
              f"alpha {krr.a}, {ac.WORKERS} render workers x {ac.SLOTS} slots, {torch.get_num_threads()} torch threads",
              flush=True)


def main():
    mid = "--mid" in sys.argv
    argv = [a for a in sys.argv[1:] if a != "--mid"]
    run_dir, upd = Path(argv[0]), int(argv[1])
    outdir = Path(argv[2]) if len(argv) > 2 else run_dir
    torch.set_num_threads(int(os.environ.get("AC_THREADS", 3)))
    torch.manual_seed(0)
    np.random.seed(0)
    fc = FinalCheck(run_dir, upd, outdir)
    fc.evaluate(upd, ac.N_EP_MID if mid else ac.N_EP_FINAL, ac.SEED_MID if mid else ac.SEED_FINAL)
    p = outdir / f"eval_{upd}.json"
    e = json.loads(p.read_text())
    e["device"], e["final"] = "cpu-fp32", not mid
    p.write_text(json.dumps(e, indent=1))
    fc.vec.close()
