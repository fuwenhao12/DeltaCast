# DeltaCast

DeltaCast is a two-stage residual correction framework that adapts frozen global weather forecast backbones to regional forecasting. It is evaluated on three settings: southwest China with Pangu-Weather, southwest China with AIFS-Single v1.0, and the Rocky Mountains.

## Overview

DeltaCast keeps a global backbone (Pangu-Weather or AIFS-Single) frozen and learns a compact correction on top of it. Stage 1 (`train/train_stage1.py`, `train/barrier_backbone.py`) maps the backbone forecast and its recent history to a corrected regional field. The residual head (`train/train_head.py`) combines that field with initialization-time vertical profiles and land-surface state. The two stages are trained in sequence on precomputed backbone rollouts. Single-stage baselines (`train/train_single_stage_47ch.py`, `train/train_single_stage_full_input.py`), a joint-training variant (`train/train_joint.py`), and per-gridpoint regression baselines (`baselines/`) are provided for comparison.

## Repository layout

- `train/`: backbone definitions, shared utilities, and training or precomputation scripts.
- `eval/`: main evaluation, ablations, AIFS adaptation, and Rocky Mountains evaluation scripts.
- `baselines/`: per-gridpoint Linear, ridge, and bagged-ridge baselines.
- `figures/`: figure scripts for Figures 2-4 and Appendix Figures A1-A4.
- `pipeline/`: data download, conversion, rollout, profile preparation, and background-generation scripts.
- `data_splits/`: split membership, normalization statistics, and domain or variable definitions.
- Shared modules used by scripts in these directories: `eval/eval_common.py`, `figures/map_helpers.py`, `train/joint_common.py`, `train/losses.py`, `train/single_stage_47ch_common.py`, `train/single_stage_model.py`, `train/terrain_backbone.py`, and `train/barrier_backbone.py`.

## Environment

Python 3.12 with `pip install -r requirements.txt`. System tools `curl` and the `eccodes` library are also required. Weight and data paths follow the placeholders used in the scripts: data under `/data/deltacast/`, model weights under `/data/models/pangu/` and `/data/models/aifs/`, and checkpoints or runtime slot lists under `/root/deltacast/`. Edit the path constants at the top of each script to match the local environment. Training scripts are designed for a single 40 GB GPU; residual-head training peaks at 1.3 GB of GPU memory.

## Data and weights

- `data_splits/southwest_china_split.json`: 1,024 train, 428 validation, 519 test slots.
- `data_splits/rockies_2020_split.json`: 540 train, 82 validation, 330 test slots (training period July 2019 - June 2020; the six- and nine-month training subsets used in the paper are the last 228 and 347 entries).
- `data_splits/aifs_2020_split.json`: 251 train slots (233 with complete AIFS forecasts), 83 validation, 60 test slots.
- `data_splits/aifs_autumn_2020_split.json`: 205 autumn 2020 training slots.
- `data_splits/aifs_january_2021_test.json`: 124 test slots for January 2021.
- `data_splits/meta_five_year.json`: timeline days, hours, and mask.
- `data_splits/norm_five_year.json`: five-year normalization statistics.
- `data_splits/norm_southwest_china.json`: southwest China training-slot normalization statistics.
- `data_splits/norm_rockies.json`: Rocky Mountains normalization statistics.
- `data_splits/domain_and_variables.json`: variable, window, and domain definitions.
- `figures/data/eval_rockies.json`: twelve-month Rocky Mountains evaluation results (540/82/330) used for the Rocky Mountains curve of Figure 2. The figure scripts read their inputs from `/data/deltacast/figure_data/`; copy this file there before running `figures/fig2_scaling_and_transfer.py`.
- Pangu-Weather ONNX weights: `/data/models/pangu/pangu_weather_6.onnx`.
- AIFS-Single v1.0 weights: `/data/models/aifs/aifs-single-mse-1.0.ckpt`; `pipeline/aifs_reference.py` wraps inference with `anemoi-inference`.
- Initialization-time profiles for 2021-2024 are stored in `/data/deltacast/profiles_2021_2024/`.
- Map figures read Natural Earth GeoJSON files from `/data/deltacast/naturalearth/`.

Export runtime slot files before running the commands below:

```bash
python pipeline/export_split_files.py --out-dir /root/deltacast
python pipeline/export_split_files.py --selftest
```

This writes `slots_train.json`, `slots_val.json`, `slots_test.json`, `slots_january_2021.json`, and `rockies_splits.json` (copy the latter to `/data/deltacast/rockies_2020/data/splits.json`).

## Reproduction commands

### Table 1: southwest China main results

```bash
python pipeline/make_directional_barrier.py
python train/common.py
python train/train_stage1.py --seed 1701 --steps 8000 --out /data/deltacast/southwest_china/ckpt/stage1_seed1701
python train/precompute_stage1.py --checkpoint /data/deltacast/southwest_china/ckpt/stage1_seed1701/checkpoint.pt --out-dir /data/deltacast/southwest_china/stage1_pool
python train/train_head.py --seed 1701 --epochs 400 --stage1-dir /data/deltacast/southwest_china/stage1_pool --outdir /data/deltacast/southwest_china/ckpt/head_seed1701
python eval/eval_main.py --out /data/deltacast/southwest_china/eval_main.json
python train/train_single_stage_47ch.py --seed 1701 --steps 8000 --batch 4 --out /data/deltacast/southwest_china/single_stage_direct/ckpt_seed1701
python eval/eval_single_stage.py --single-ckpt /data/deltacast/southwest_china/single_stage_direct/ckpt_seed1701/checkpoint.pt --out /data/deltacast/southwest_china/single_stage_direct/eval_single_stage.json
python train/train_single_stage_full_input.py --seed 1701 --steps 8000 --out /data/deltacast/joint_pools/ckpt/single_stage_47ch_seed1701
python train/train_joint.py --seed 1701 --steps 12000
python train/train_head_ablation.py --ablation no_profiles --seed 1701 --epochs 400 --outdir /data/deltacast/southwest_china/ablation/head_no_profiles_seed1701
python baselines/fit_linear_anchor.py
python baselines/bagged_ridge_main.py --stage all
```

### Ablations and supporting evaluations

```bash
python eval/eval_head_ablation.py
python eval/eval_head_ablation_seeds.py
python eval/eval_independent_seeds.py
python eval/eval_terrain_intervention.py
python eval/eval_horizon.py
python eval/eval_aboveground.py
python eval/eval_stage1_only.py --pools /data/deltacast/southwest_china/stage1_pool --out /data/deltacast/southwest_china/eval_stage1_only.json
python eval/eval_ridge_cuts.py
python eval/eval_ridge_boundary_trim.py
python baselines/bagged_ridge_controls.py --suites full_year_2020,december_2020,rockies
python eval/eval_head_budget.py --out /data/deltacast/southwest_china/budget/budget_curve.json
```

### Table 2 and AIFS adaptation

```bash
python pipeline/download_arco_2020.py
python pipeline/convert_n320_2020.py
python pipeline/aifs_rollout_arco_2020.py
python pipeline/pangu_background_arco_2020.py
python pipeline/download_arco_2021.py
python pipeline/convert_n320_2021.py
python pipeline/aifs_rollout_2021.py
python pipeline/prepare_profiles_2021.py --slots /data/deltacast/arco_aifs_2021_n320/slots_january_2021.json --src /data/deltacast/arco_aifs_2021 --out-dir /data/deltacast/southwest_china/independent_seeds/aifs2021/profiles_2021 --workers 2 --verify-850
python pipeline/prepare_december_2020_data.py
python pipeline/pangu_background_december_2020.py
python train/train_aifs_multimodel.py --mode stage1 --split-tag full_year_2020 --seed 1701 --steps 6000
python train/train_aifs_multimodel.py --mode cascade --split-tag full_year_2020 --seed 1701 --steps 6000
python eval/eval_aifs_multimodel.py --mode full_year_2020
AIFS_ADAPTATION_ROOT=/data/deltacast/multibackbone/aifs_adaptation SEED=1701 FULL_STEPS=6000 python train/train_aifs_finetune.py
AIFS_ADAPTATION_ROOT=/data/deltacast/multibackbone/aifs_adaptation SEED=1701 FULL_STEPS=6000 python train/train_aifs_refit_head.py
AIFS_ADAPTATION_ROOT=/data/deltacast/multibackbone/aifs_adaptation python eval/eval_aifs_adaptation.py --final
python eval/eval_aifs_december.py
python eval/eval_aifs_january.py
```

### Rocky Mountains

`data_splits/rockies_2020_split.json` holds the twelve-month training split (540 slots, July 2019 - June 2020) used for the paper's Rocky Mountains results. The scripts below build the 2020 portion of the source fields; the July-December 2019 training slots come from the same extraction with an earlier start date.

```bash
python pipeline/download_rockies_2020.py --out /data/deltacast/rockies_init_2020
python pipeline/download_rockies_init_2020.py --workers 6
python pipeline/build_rockies_autumn_2020_data.py
python pipeline/build_rockies_2020_data.py
python pipeline/make_rockies_background_2020.py
python train/train_stage1_rockies.py --steps 6000 --seed 1701 --lr-head 1e-3 --lr-rest 1e-5 --out /data/deltacast/rockies_2020/ckpt/stage1_seed1701
python train/precompute_stage1_rockies.py --out /data/deltacast/rockies_2020/stage1_pool
python train/train_head_rockies.py --seed 1701 --epochs 400 --out /data/deltacast/rockies_2020/ckpt/head_seed1701
python eval/eval_rockies.py --out /data/deltacast/rockies_2020/eval --B 1000 --rng 20261219 --threads 8
```

### Figures and Appendix tables

```bash
python eval/eval_later_years.py
python figures/fig2_scaling_and_transfer.py
python figures/fig3_cross_backbone_stability.py
python figures/fig4_physical_fidelity.py
python figures/figA1_head_sample_scaling.py
python figures/figA2_terrain_interventions.py
python figures/figA3_intervention_channels_leads.py
python figures/figA4_channel_mse_acc.py
```

| Output | Scripts |
|---|---|
| Table 1 | `eval/eval_main.py`, `eval/eval_single_stage.py`, `baselines/fit_linear_anchor.py`, `baselines/bagged_ridge_main.py` |
| Table 2 | `eval/eval_aifs_multimodel.py`, `eval/eval_aifs_adaptation.py`, `eval/eval_aifs_december.py`, `eval/eval_aifs_january.py`, `eval/eval_rockies.py` |
| Figure 2(a), head-training budget curve | `eval/eval_head_budget.py` |
| Appendix table: eight evaluation cuts | `eval/eval_ridge_cuts.py` |
| Appendix table: evaluation on later years | `eval/eval_later_years.py` |
| Figures 2-4 | `figures/fig2_scaling_and_transfer.py`, `figures/fig3_cross_backbone_stability.py`, `figures/fig4_physical_fidelity.py` |
| Appendix figures A1-A4 | `figures/figA1_head_sample_scaling.py`, `figures/figA2_terrain_interventions.py`, `figures/figA3_intervention_channels_leads.py`, `figures/figA4_channel_mse_acc.py` |

## Additional controls and utilities

- `train/train_stage1_noterrain.py` → `train/precompute_stage1_noterrain.py`: no-terrain control that trains the first-stage corrector with zeroed terrain inputs and precomputes its pool. Train a residual head on that pool with `train/train_head.py --stage1-dir <pool>` and score the first stage alone with `eval/eval_stage1_only.py --pools <pool>`. To score the no-terrain cascade, point the Stage-1 pool, Stage-1 checkpoint, and head checkpoint paths in `train/common.py` (`STAGE1_POOL`, `STAGE1_CKPT`, `CKPT_ROOT`) to the no-terrain outputs and run `eval/eval_main.py`.
- `eval/eval_single_stage_seeds.py`: evaluates the three-seed single-stage models and their ensemble predictions.
- `train/precompute_single_stage_47ch.py`: precomputes 47-channel inputs and targets for a single-stage checkpoint; `--checkpoint` and `--out-dir` are required.
- `train/precompute_joint.py`: precomputes Stage-1 outputs, head inputs, and targets for joint training.
- `pipeline/check_rollout_coverage.py`: checks AIFS rollout temporal coverage against the ERA5 GRIB coverage index and writes `coverage_check.json`.
- `pipeline/pangu_background_rockies.py`: generates Pangu background forecasts for the Rocky Mountains dataset.
- `pipeline/scan_era5.py`: scans ERA5 GRIB files and records variable-level temporal coverage in `era5_coverage.json`.

```bash
python train/train_stage1_noterrain.py --seed 1701 --steps 8000 --out /data/deltacast/southwest_china/ckpt/stage1_noterrain_seed1701
python train/precompute_stage1_noterrain.py --checkpoint /data/deltacast/southwest_china/ckpt/stage1_noterrain_seed1701/checkpoint.pt --out-dir /data/deltacast/southwest_china/stage1_pool_noterrain
python train/train_head.py --seed 1701 --epochs 400 --stage1-dir /data/deltacast/southwest_china/stage1_pool_noterrain --outdir /data/deltacast/southwest_china/ckpt/head_noterrain_seed1701
python eval/eval_stage1_only.py --pools /data/deltacast/southwest_china/stage1_pool_noterrain --seeds 1701 --out /data/deltacast/southwest_china/eval_stage1_only_noterrain.json
python eval/eval_single_stage_seeds.py
python train/precompute_single_stage_47ch.py --checkpoint /data/deltacast/southwest_china/single_stage_direct/ckpt_seed1701/checkpoint.pt --out-dir /data/deltacast/southwest_china/single_stage_pool
python train/precompute_joint.py --seed 1701
python pipeline/check_rollout_coverage.py
python pipeline/pangu_background_rockies.py --out /data/deltacast/rockies/pangu_background
python pipeline/scan_era5.py
```

## Glossary

- **slot**: one forecast case, identified by its initialization time.
- **background**: the backbone's own earlier forecasts used as input to the correction stage.
- **profiles**: temperature and humidity vertical profiles interpolated to the regional grid.
- **pool**: precomputed Stage-1 outputs stored per slot for head training.
- **linear anchor**: the per-gridpoint Linear baseline of the paper, a closed-form 13-feature map fit on the training slots.
- **cascade**: Stage-1 forecast followed by the residual output head.

## License

Code is released under the Apache License 2.0 (see `LICENSE`). Third-party weights and data keep their own licenses: Pangu-Weather weights CC-BY-NC 4.0; AIFS-Single v1.0 weights CC-BY-4.0; ERA5 and ERA5-Land under the Copernicus licence; GHCN-Daily and Natural Earth public domain.
