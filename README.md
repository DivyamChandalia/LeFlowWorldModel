# LeFlowWorldModel: flow-matching JEPA world models trained with SIGReg

<p align="center">
  <img src="paper/figs/v2/teleport/imagination_k4_lewm.gif" width="32%" alt="LeWM imagining the teleport maze">
  <img src="paper/figs/v2/teleport/imagination_k4_seqflow_k4.gif" width="32%" alt="seq-flow (K=4) imagining the teleport maze">
  <img src="paper/figs/v2/teleport/imagination_k4_dfseqflow_k4.gif" width="32%" alt="DF seq-flow (K=4) imagining the teleport maze">
</p>

<p align="center"><em>Open-loop imagination in the OGBench teleport maze. LeWM, the flow-matching seq-flow and the
diffusion-forcing (DF) seq-flow (K = 4 flow steps) get the same 3 history frames and the same 100 recorded actions; the
agent's position is decoded from each model's latent by a probe. Black: the true path, which enters a teleporter and
jumps to one of three exits. LeWM imagines one deterministic future; the flow models sample several (8 each).</em></p>

Code and result data for the draft **"Training Self-Supervised Flow-Matching World Models with SIGReg: Collapse Modes, a Recipe, Branching, and Endpoint Optimism in Planning"** (draft PDF: [`paper/main.pdf`](paper/main.pdf), LaTeX sources in [`paper/`](paper/)).

The paper replaces the deterministic predictor of [LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM) with a
conditional flow-matching predictor, trained jointly with the encoder under the SIGReg regulariser, and compares it with
LeWM on Push-T and on a stochastic OGBench teleport maze. Everything ran on one 4 GB GPU at 112 px.

## Layout

| Path | Contents |
|---|---|
| `jepa.py`, `module.py` | LeWM model code from the upstream repository (MIT, see `LICENSE_upstream_LeWM_MIT.txt`) |
| `fmjepa/lewm_fm.py` | training: encoder, flow-matching sequence predictor, SIGReg, BatchNorm recalibration |
| `fmjepa/prep_data.py`, `prep_vpt.py` | dataset caches for Push-T and the teleport maze |
| `fmjepa/plan_*.py`, `diag_*.py`, ... | planning and the evaluations reported in the paper |
| `experiments/runs.tsv` | every trained model: name, purpose, where it is used in the paper, exact training command |
| `experiments/evaluate.sh` | the evaluation commands behind each result, grouped by result |
| `paper/data/`, `fmjepa/runs/`, `fmjepa/logs/` | result files the figures are drawn from, plus those behind the in-text numbers |

## Setup

```bash
conda create -n fmjepa python=3.11 && conda activate fmjepa
pip install -r requirements.txt
```

Models and caches are stored under `~/.stable_worldmodel/` (checkpoints in `~/.stable_worldmodel/fmjepa_ckpt/`).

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
- **Official LeWM checkpoint** (only for the angle comparison in Sec. VI): `weights.pt` and `config.json` from
  [huggingface.co/quentinll/lewm-pusht](https://huggingface.co/quentinll/lewm-pusht) in
  `~/.stable_worldmodel/checkpoints/hf_pusht/`.

## Reproducing the results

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
2. **Train** the models in [`experiments/runs.tsv`](experiments/runs.tsv), from the repository root:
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
  evaluations random from run to run (paper, Appendix A). All reported LeWM results at the reported weights use the
  fixed version; the 4k-step λ screen predates it.
- Planning success has a large run-to-run spread (up to 14 points between planning seeds of one model), so compare
  models over the full set of planning and training seeds.

## License

MIT (see [`LICENSE`](LICENSE)). `jepa.py` and `module.py` come from the upstream LeWM repository under its own MIT
licence (`LICENSE_upstream_LeWM_MIT.txt`).
