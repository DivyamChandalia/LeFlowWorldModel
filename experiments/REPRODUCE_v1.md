# Revision 1: reproducing the small-scale study

Revision 1 of the paper ("initial ideation and small-scale testing") is
[`paper/main.pdf` at commit 8a418ef](https://github.com/DivyamChandalia/LeFlowWorldModel/blob/8a418ef3416762de4951982067dd34b96440bf98/paper/main.pdf).
Its commands are in [`runs.tsv`](runs.tsv) and [`evaluate.sh`](evaluate.sh); its results are in `paper/data/`,
`fmjepa/runs/` and `fmjepa/logs/`. Revision 2 keeps the small-scale failure-mode runs (Fig. 3) from this study.

Everything in v1 ran on one 4 GB GPU at 112 px. Models and caches are stored under `~/.stable_worldmodel/`
(checkpoints in `~/.stable_worldmodel/fmjepa_ckpt/`).

## Data

- **Push-T**: 500 episodes of 101 frames at 224 px, collected with stable-worldmodel's own Push-T collection policy
  (`WeakPolicy`, random actions near the block):
  ```bash
  python fmjepa/collect_pusht.py 500 ~/.stable_worldmodel/pusht_expert_train.h5
  python fmjepa/prep_data.py        # 112 px cache in ~/.stable_worldmodel/fmjepa_cache
  ```
  The paper's file was collected the same way, but its seed was not recorded and the file is not distributed here
  (SHA-256 `fde403f2551c6143560dd31d440c9bd3ca71f725d510c06f8b38e26d4830095a`; available from the author on request).
  A from-scratch reproduction therefore uses a newly collected dataset: the protocol is the same, but its numbers are
  not expected to match the paper's exactly, and the paper's seed spreads (measured on one fixed dataset) do not bound
  that difference.
- **Teleport maze**: OGBench `pointmaze-teleport-navigate-v0`, rendered to 64 px with the agent-tracking camera
  (`fmjepa/assets/point_visual.xml`), keeping episodes that contain a teleport:
  ```bash
  python -c "import ogbench; ogbench.download_datasets(['pointmaze-teleport-navigate-v0'])"   # -> ~/.ogbench/data/pointmaze-teleport-navigate-v0{,-val}.npz
  MUJOCO_GL=egl python fmjepa/prep_vpt.py 80 25   # 80 training, 25 validation episodes
  ```
  Rendering is headless through MuJoCo's EGL backend (`MUJOCO_GL=egl`, needs the system EGL library, e.g. `libegl1`).
- **Official LeWM checkpoint** (only for the angle comparison in revision 1, Sec. VI): `weights.pt` and `config.json` from
  [huggingface.co/quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht) in
  `~/.stable_worldmodel/checkpoints/hf_pusht/`.

## Reproducing revision 1

**Redraw the paper's figures from the bundled results** (no training needed):
```bash
cd paper/figs && python make_figs.py
OUT=tele_samples.pdf python teaser_plot.py ../../fmjepa/runs/tele_samples_T58_K16_fixed.npz ../../fmjepa/runs/tele_samples_TR_lewm037_fixed.npz
```
A few panels (Fig. 4, 5a,b, 6, 9) plot values typed into `make_figs.py` from the evaluation logs in `fmjepa/logs/`; the
comment above each value, and the end of `experiments/evaluate.sh`, name the source.

**Rerun from scratch.** Training and evaluation write into `fmjepa/runs/`, `fmjepa/logs/` and `paper/data/`, which hold
the archived results above, and into `~/.stable_worldmodel/` (data caches, checkpoints) and `~/.ogbench/`. Work in a
copy, with its own home directory, so neither the archive nor existing caches are touched:
```bash
cp -r LeFlowWorldModel LeFlowWorldModel-rerun && cd LeFlowWorldModel-rerun
export HOME=$PWD/home && mkdir -p $HOME/.stable_worldmodel   # caches, checkpoints and OGBench data go here
```
1. **Data**: as in [Data](#data) above.
2. **Train** the models in [`runs.tsv`](runs.tsv), from the repository root:
   ```bash
   tail -n +2 experiments/runs.tsv | cut -f1,4 | while IFS=$'\t' read -r run cmd; do $cmd > fmjepa/logs/$run.log 2>&1; done
   ```
   Training writes `fmjepa/runs/<run>/` (metrics) and `$HOME/.stable_worldmodel/fmjepa_ckpt/<run>.pt`. The `used_in`
   column says which figure or section each model feeds; train only those you need. A 20k-step Push-T model takes a
   few hours on a 4 GB laptop GPU.
3. **Evaluate**: run the command behind each result, in the order of the paper, and keep its output in a fresh log
   (several diagnostics print their results only to the terminal):
   ```bash
   RERUN_IN_COPY=1 bash experiments/evaluate.sh 2>&1 | tee fmjepa/logs/rerun_evaluate.log
   ```
   Blocks are independent; the script refuses to run in the original checkout, marked by `ARCHIVED_RESULTS`.
4. **Figures**: update the typed-in values listed at the end of `evaluate.sh` from `rerun_evaluate.log` (the other
   files in `fmjepa/logs/` of the copy are the archived logs), then redraw as above.

## Notes

- Evaluations recalibrate BatchNorm statistics with only the BatchNorm layers in train mode (`recalib_bn` in
  `fmjepa/lewm_fm.py`). An earlier version left LeWM's predictor dropout active during recalibration, which made LeWM
  evaluations random from run to run (revision 1, Appendix A). All reported LeWM results at the reported weights use the
  fixed version; the v1 4k-step λ screen predates it.
- Planning success has a large run-to-run spread (up to 14 points between planning seeds of one model in v1), so
  compare models over many starts and seeds; the v2 Push-T comparison uses 500 shared starts.
