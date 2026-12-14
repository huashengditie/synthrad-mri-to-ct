# 2.5D MRI-to-CT Synthesis for Head and Neck Radiotherapy

Synthetic CT (sCT) from MRI for MRI-only radiotherapy planning, on the head and neck data of SynthRAD2025 Task 1 (221 patients, three centres). The model was optimised one factor at a time, every step was compared with paired statistics, and the held-out test set was scored once, after everything had been frozen.

**Report:** [`paper/report.pdf`](paper/report.pdf) (LNCS format, 8-page body plus references; LaTeX source in `paper/`).

## Result in One Line

On 31 held-out test patients, the final model (**BLEND**) reached a body MAE of **75.3 HU** against **81.6 HU** for a 54M-parameter U-Net baseline trained with the same recipe: **−6.3 HU** (95% bootstrap CI −7.2 to −5.5; exact Wilcoxon p = 9.3 × 10⁻¹⁰), better in **31 of 31** patients, with half the parameters per network.

## Method

| Step | Description |
|---|---|
| Network | UNet++ with a ResNet-34 encoder trained from scratch (25.8M parameters), L1 loss, 80 epochs, Adam, EMA 0.999 |
| Input | 5 adjacent axial slices (2.5D), native 1 mm grid, 256 × 256 training crops |
| Test-time augmentation | Mean of the prediction and the left–right flipped prediction |
| **ENS3** | Voxel-wise mean of three TTA models: 2.5D seed 42, 2.5D seed 43, 2D (1 slice) |
| Bone specialist | Same 2.5D UNet++, loss weight 2 for voxels above 300 HU |
| **BLEND** | `0.7 × ENS3 + 0.3 × bone specialist`; the weight was chosen on the 34 validation patients |

Baseline for every comparison: a 54M-parameter pix2pix-style U-Net generator trained with the same L1 recipe.

## Effectiveness

Patient means; body MAE in HU (lower is better). Each row adds one change to the row above it.

| Model | Validation (n = 34) | Test (n = 31) | Test bone MAE | Test bone Dice | Test bone HD95 (mm) |
|---|---|---|---|---|---|
| U-Net 54M (baseline) | 83.50 | 81.62 | 213.2 | 0.780 | 6.12 |
| U-Net 11M | 81.83 | 80.25 | 208.5 | 0.787 | 6.13 |
| UNet++ 2D | 81.16 | 79.44 | 202.5 | 0.796 | 5.78 |
| UNet++ 2.5D | 79.84 | 77.45 | 194.4 | 0.805 | 5.83 |
| 2.5D + TTA | 79.04 | 76.58 | 192.1 | 0.808 | 5.99 |
| ENS3 | 78.14 | 75.68 | 191.4 | 0.809 | 6.21 |
| **BLEND** | **77.82** | **75.31** | 185.0 | 0.814 | 5.74 |

- **Image quality (test, BLEND):** PSNR 28.66 dB, SSIM 0.874, MS-SSIM 0.952, LPIPS 0.110.
- **Every step helped:** all five sequential steps lowered body MAE on both validation and test; each test step was significant after Holm correction (p ≤ 6 × 10⁻⁴).
- **By centre (test body MAE, A / C / D):** BLEND 58.2 / 114.5 / 60.7 HU; baseline 63.4 / 122.9 / 66.7 HU. Centre C, which has small-field diagnostic MRI, remains the hardest.
- **Robustness (post hoc, non-test patients only):**
  - In centre-stratified 3-fold cross-validation over 190 patients, the 2.5D UNet++ with TTA beat the baseline by 5.48 HU (CI −5.91 to −5.08) in 186 of 190 patients, in every fold and every centre.
  - A transformer bottleneck gave no gain (−0.01 HU).
  - An Optuna hyperparameter search landed within the seed-to-seed range (−0.26 HU).

All numbers are copied from `results/test/stats_summary.csv`, `results/test/stats_paired.csv` and `results/validation/stats_summary.csv`.

## Efficiency

| | 54M U-Net (baseline) | UNet++ 2.5D | BLEND |
|---|---|---|---|
| Parameters per network | 54M | 25.8M | 4 UNet++ networks (~25.8M each) |
| Training time per epoch (median, one NVIDIA A40) | 41 s | 103 s (≈ 2.3 h for 80 epochs) | — |
| Inference per volume | — | 0.8 s | 11.2 s (8 forward passes) |
| Test body MAE | 81.6 HU | 77.5 HU | 75.3 HU |

- **Where the gain comes from:** a three-seed ensemble of the 54M baseline gained only 1.24 HU, and BLEND still beat it by 4.43 HU. So about 78% of BLEND's gain comes from the design, not from ensembling.
- **Choosing at deployment:** the components act on trained networks, so inference can follow the compute budget. A single 2.5D UNet++ suits time-critical replanning; the full BLEND suits offline planning, where its last 2.1 HU costs about 10 s more per patient.

## Evaluation Protocol

- **Scoring region:** everything is scored inside the patient region (`MRI > −2.999`) against the reference CT clipped to [−1024, 3000] HU.
- **Metrics:** body MAE; MAE by tissue class (air < −200 HU, soft tissue, bone ≥ 250 HU); bone Dice; 3D bone HD95 at the true voxel spacing; plus the official SynthRAD2025 image metrics.
- **Statistics:** paired differences use 10 000-resample bootstrap CIs, Wilcoxon tests and Holm correction.
- **One-time test:**
  - The test set was scored once, after the checkpoints, blend weight, scripts and analysis had been frozen.
  - The scorer refuses the test split unless an explicit unseal file exists.
  - `evaluation/frozen_test_protocol/` holds the exact scripts of that one-time run.
- **Self-test:** `python evaluation/selftest_validate.py` runs 51 checks of the scorer on synthetic data, with no patient data needed.

## Repository Layout

```
paper/                     report.pdf, LaTeX source, figures, LNCS class files
pipeline/
  mri2ct/                  train.py, infer.py, ensemble.py, blend.py, preprocess.py, dataset.py,
                           unetpp.py, archs.py, models.py, slab.py (2.5D slices), common.py (NIfTI IO), split tools
  configs/templates/       the six run configurations
  pbs/                     PBS Pro deployment: submit_all.sh queues smoke test -> prep -> 6 training jobs -> finish
  tests/                   adapter tests and a fixture generator
evaluation/
  validate.py              scorer for every reported MAE / Dice / HD95 / paired statistic
  selftest_validate.py     51 checks on synthetic data
  frozen_test_protocol/    the scripts of the one-time test evaluation
results/                   summary tables (test and validation), training curves, software versions
requirements.txt           environment
```

## Environment

The reported runs used Python 3.9, PyTorch 2.6.0 + CUDA 12.4 and one NVIDIA A40 per training job.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
export MRI2CT_HU_MAX=2000          # CT window top used for all reported runs
```

## Running

On a PBS Pro GPU cluster, one command queues the whole chain. Jobs depend on each other, so nothing starts if an earlier step fails:

```bash
BASE=/path/to/project bash pipeline/pbs/submit_all.sh   # options: EPOCHS, HU_MAX, WALL_H, SEQUENTIAL, PROJECT, QUEUE, SEL, DRY_RUN
```

To run step by step on one GPU:

```bash
B=pipeline/mri2ct
python $B/make_split.py   --nb04_splits <split.csv> --data_dir $DATA --out split.csv
python $B/make_configs.py --templates pipeline/configs/templates --out configs --data_dir $DATA --split split.csv --cache cache --epochs 80
python $B/preprocess.py   --data_dir $DATA --split split.csv --out cache --spatial_mode native_crop --only train,val --config configs/unetpp_25d5.yaml
python $B/train.py --config configs/unetpp_25d5.yaml --model unet --run_id unetpp_25d5_full --hours 7
python $B/infer.py --config configs/unetpp_25d5.yaml --model unet --checkpoint runs/unetpp_25d5_full/checkpoints/unet/best_gen.pt \
                   --split val --tta flip --fill_outside --out_dir results/pred_val/unetpp_25d5_tta/unet
# then ensemble.py (ENS3) and blend.py select / apply, as in pipeline/pbs/job_finish.sh
```

Paths in `pipeline/configs/templates/` and `evaluation/frozen_test_protocol/` are placeholders (`/path/to/...`); set them to your own layout.

## Data

SynthRAD2025 Task 1 head and neck: 221 paired MRI–CT volumes from centres A (91), C (65) and D (65), split 156 / 34 / 31 (train / validation / test), stratified by centre. The data, patient images, predictions and model weights are **not** included in this repository. The SynthRAD2025 dataset is described in Thummerer et al. (2025) and distributed by the challenge organisers.

## Acknowledgements

- SynthRAD2025 challenge organisers, for the dataset and the official evaluation code (github.com/SynthRAD2025/evaluation, MIT licence).
- The UNet++ design follows Zhou et al. (2018) and a top SynthRAD2025 entry (Boussot et al., 2025). The full reference list is in the report.
