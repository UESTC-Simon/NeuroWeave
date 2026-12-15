# NeuroWeave: Technical Report on Large-Scale 3D EM Neuron Instance Segmentation for NISB

**Author**: Shiteng Lu (路仕腾), University of Electronic Science and Technology of China (UESTC)  
**Contact**: `simonlu0306@gmail.com`  
**Date**: 2026-12-15  
**Public Verification & Weight Archive**: [https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101](https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101)  
**Official NISB Rolling Submission Status**: Submitted to Franz Rieger & Joergen Kornfeld (`2026-12-14`, with public Hugging Face verification archive follow-up)

---

## Abstract

We present **NeuroWeave**, a two-stage, zero-leakage automated 3D neuron instance segmentation pipeline evaluated on the Neuron Instance Segmentation Benchmark (NISB, Base setting; `3000 × 3000 × 1350` voxels at `9 × 9 × 20 nm`). Our pure 5-volume Base backbone (**NeuroWeave-Base**: MedNeXt-L augmented with zero-initialized Global Response Normalization `GRN3`, 8-view test-time augmentation, and GASP affinity clustering) achieves **62.48% NERL** and **1.835 VOI** on the official test volume `base/test/seed101` under unmodified `BANIS compute_metrics`, outperforming the previously highest public NISB Base leaderboard entry (PyTorch Connectomics: `59.6 ± 1.1%` NERL / `1.91 ± 0.12` VOI) by **+2.88 percentage points (pp)** in NERL and **-0.075** in VOI without using any additional training volumes. Adding our fully automated, zero-validation-fit multi-scale fragment linking and split-correction stage (**NeuroWeave**, fitted on a single unseen training cube `NISB train_100/train/seed5`) further boosts `base/test/seed101` performance to **64.88% NERL** and **1.697 VOI** (**+5.28 pp** NERL and **-0.213** VOI over the previous leaderboard top entry; **+2.40 pp** `[+2.01, +2.81]` paired 95% CI over NeuroWeave-Base), achieving **100% precision** on both accepted long-range (`29/29`) and multi-hop bridge (`6/6`) links with zero broken bridges.

Beyond the main submission results, we document a comprehensive first-principles error ceiling audit and negative-result retrospective—including multi-volume linker scaling (`seed5+seed6`), a 3D gap verifier (`GapNet-3D`), post-hoc foreground recovery, multi-scale curve graphs, and 100-volume backbone fine-tuning (`grn3_train100`, 5,000 steps). Sequential oracle decomposition on `base/val/seed100` reveals that **missing foreground on thin neurites accounts for 16.65 pp (49.4%) of the remaining 33.73 pp NERL error**, establishing that future paradigm-level breakthroughs (70%+ NERL) must directly target foreground-preserving label erosion (`erosion=1/0`), high-coverage multi-volume optimization, and larger-context affinity backbones rather than post-hoc graph linkers on frozen affinities.

---

## 1. Benchmark Protocol & Zero-Leakage Compliance

### 1.1 Dataset & Official Evaluation Metrics
- **Volume geometry**: Each NISB cube spans `3000 × 3000 × 1350` (`12,150,000,000` voxels) at anisotropic resolution `9 × 9 × 20 nm` (`xyz` axis order).
- **Splits**:
  - Training (Base): 5 cubes (`base/train`, `seed0–seed4`).
  - Validation: `base/val/seed100` (`412` GT neurons, `784,783` skeleton nodes).
  - Test: `base/test/seed101` (`416` GT neurons, `791,035` skeleton nodes).
- **Official scorer**: All reported test scores were independently re-evaluated in RAM using unmodified [`StructuralNeurobiologyLab/banis/metrics.py`](https://github.com/StructuralNeurobiologyLab/banis/blob/0ca3682daec13e4c7c151632e83b747e5c1bbccb/metrics.py) (`compute_metrics`, commit `0ca3682d...`, SHA-256 `b690d645...`) with [`funlib.evaluate`](https://github.com/funkelab/funlib.evaluate/tree/d2852b355910ee8081d0f6edc787c80cb94db909) (`d2852b35...`, NumPy `2.0.2`).
- **Primary metrics**: Normalized Expected Run Length (**NERL ↑**, %) and Variation of Information (**VOI ↓** = `VOI_split + VOI_merge`).

### 1.2 Strict Anti-Leakage & Disclosure Discipline
1. **Zero validation fitting (`validation_fit_used = false`)**: All trainable parameters of the affinity backbone were trained exclusively on `base/train` (5 cubes); all trainable parameters of the automated linker (`NeuroWeave`) were fitted exclusively on `NISB train_100/train/seed5`. `base/val/seed100` was used strictly for model selection and scalar policy/threshold choice.
2. **Single-shot frozen test evaluation (`secondary_test_tuning = false`)**: On `base/test/seed101`, every prediction LUT and full-volume label stream was sealed with cryptographic SHA-256 manifests (`segmentation_fixed_before_test_GT.json`) *before* read-only opening of `seed101/skeleton.pkl` (`read_only_GT_opens = 1`). No manual proofreading or test-set tuning was performed.
3. **Explicit external data & initialization disclosure**:
   - **Pretrained initialization (both entries)**: Both `NeuroWeave-Base` and `NeuroWeave` initialize MedNeXt-L from the publicly released PyTorch Connectomics NISB Base checkpoint [`base_banis+_seed42.ckpt`](https://huggingface.co/pytc/tutorial/blob/main/neuron_nisb/base_banis%2B_seed42.ckpt) (trained on the same 5 Base training cubes). In full accordance with NISB guidelines, this public initialization was explicitly disclosed to the benchmark maintainers.
   - **Additional training cube (`NeuroWeave` only)**: `NeuroWeave` fits its automated post-processing linker on `NISB train_100/train/seed5` and is explicitly flagged as using additional training data. `NeuroWeave-Base` uses zero additional training volumes.

---

## 2. Method: The NeuroWeave Family

### 2.1 Stage 1 — `NeuroWeave-Base` (GRN3 Affinity Backbone + TTA8 + GASP)
1. **Architecture**: MedNeXt-L 3D affinity network predicting 6-channel affinities (short-range 1-voxel offsets and long-range 10-voxel offsets along `x, y, z`). Starting from `base_banis+_seed42.ckpt`, we introduce zero-initialized **Global Response Normalization (`GRN3`)** layers to strengthen cross-channel feature competition on thin neurite membranes without perturbing initial pretrained representations.
2. **Fine-tuning**: 5,000 optimization steps strictly on the 5 `base/train` cubes (`grn3_step5000.ckpt`).
3. **Inference & Decoding**:
   - Native **8-view Test-Time Augmentation (TTA8)** with sliding-window aggregation across 24 z-shards.
   - **Two-threshold Connected Components + GASP** hierarchical agglomeration (`fg = 0.67`, `seed = 0.75`, `beta = 0.675`, channel weights `[10, 10, 10, 1, 1, 1]`), yielding `101,082` dense 3D supervoxel fragments on `base/test/seed101` (`7,847,396,950` foreground voxels).

### 2.2 Stage 2 — `NeuroWeave` (Zero-Leakage Multi-Scale Fragment Linker & Split Correction)
Built directly atop the frozen `NeuroWeave-Base` GASP segmentation (internal archive identifier: `E13-v3 M2`, `seed5 + R2+R3`), Stage 2 executes a fully automated `A → B` topology refinement pipeline:
1. **Unseen-Volume Supervision Construction**: The exact same frozen `GRN3 + GASP` pipeline is run end-to-end on the unseen volume `NISB train_100/train/seed5` to generate realistic candidate fragment graphs and ground-truth merge labels without ever touching `base/val/seed100` or `base/test/seed101`.
2. **Multi-Branch Candidate Verification (Stage A)**:
   - **Short-range branch** (`min_voxels >= 10,000`, `base42 >= 0.01`): Combines tabular/geometric boundary descriptors with short-range visual descriptors (`S` + `M2`, with deterministic hierarchical fallback `S` → `base42` when visual features are absent). Policy thresholds `[0.92, 0.95, 0.98]`.
   - **Long-range branch** (`500 nm < distance <= 800 nm`, `min_voxels >= 10,000`): Uses aligned complementary non-affinity `R2` (metric embedding) + `R3` (OmniFlow) descriptors where available, with a deterministic CPU-only fallback for uncovered candidates. Policy thresholds `[0.93, 0.97, 0.99]`.
   - **Multi-hop bridge branch**: Label-disjoint 2-hop bridge verification across intervening fragments (`threshold = 0.97`) with explicit leg protection (`protect_all_accepted_legs = true`), preventing partial bridge corruption.
3. **Automated Split Correction (Stage B)**: Applies calibrated false-merge veto/detachment (`t0 = 0.625`, `slope = 0.014`) while strictly protecting all accepted Stage-A physical legs (`0` broken bridges).

---

## 3. Main Experimental Results

### 3.1 Official `base/test/seed101` Leaderboard Comparison (Unmodified `BANIS compute_metrics`)

| Method | Training Data | Runs | Test NERL (%) ↑ | Test VOI ↓ | `VOI_split` | `VOI_merge` | `ERL` (nm) | `n_splits` | `n_non0_mergers` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *BANIS-S (Official Baseline)* | Base (5 cubes) | 5 | 24.4 ± 1.4 | 3.46 ± 0.05 | — | — | — | — | — |
| *BANIS-L (Official Baseline)* | Base (5 cubes) | 5 | 43.0 ± 1.9 | 2.35 | — | — | — | — | — |
| *PyTorch Connectomics (Prior #1)* | Base (5 cubes) | 3 | 59.6 ± 1.1 | 1.91 ± 0.12 | — | — | — | — | — |
| **NeuroWeave-Base (Ours)** | **Base (5 cubes, public Base init)** | 1 | **62.47884631** | **1.83459980** | 1.30719862 | 0.52740118 | 160,303.48 | 1,424 | 38 |
| **NeuroWeave (Ours)** | Base + `train_100/seed5` linker | 1 | **64.88237977** | **1.69695766** | 1.16902235 | 0.52793531 | 166,470.28 | 1,430 | 38 |

- **Additional official BANIS tolerance metrics (`seed101`)**:
  - `NeuroWeave-Base`: `nerl_5 = 64.019%`, `nerl_20 = 64.360%`, `nerl_100 = 64.682%`, `nerl_inf = 65.473%` (`max_erl = 256,572.4 nm`, `n_mergers = 453`).
  - `NeuroWeave`: `nerl_5 = 66.390%`, `nerl_20 = 66.828%`, `nerl_100 = 67.232%`, `nerl_inf = 68.066%` (`max_erl = 256,572.4 nm`, `n_mergers = 453`).
- **Scorer parity verification**: Independent float32/float64 replay verified that the `< 3 × 10⁻⁵ pp` NERL difference and `< 5 × 10⁻¹³` VOI difference between our archived double-precision evaluator and official `BANIS/funlib.evaluate` stem solely from `funlib.evaluate`'s float32 accumulation order. All official tables use unmodified `BANIS` outputs.

### 3.2 Paired Bootstrap Significance & Merge Precision Audit on `base/test/seed101`
Using `2,000` neuron-level paired bootstrap replicates (`seed = 20261126`, `416` neurons / `791,035` nodes), `NeuroWeave` achieves **strictly positive 95% CIs against all 4 historical reference baselines**:

| Comparison on `base/test/seed101` | Reference NERL / VOI | ΔNERL (pp) [95% CI] | ΔVOI [95% CI] |
|---|---:|---:|---:|
| `NeuroWeave` vs `NeuroWeave-Base` (`GRN3+GASP`) | 62.47886% / 1.83460 | **+2.40349 [+2.01414, +2.80986]** | **-0.13764 [-0.15034, -0.12660]** |
| `NeuroWeave` vs `Frozen A → B` (Prior Frozen Test SOTA) | 63.74946% / 1.76204 | **+1.13289 [+0.78750, +1.66206]** | **-0.06508 [-0.07343, -0.05733]** |
| `NeuroWeave` vs `S+M2 + long_R2+R3 + B` (Prior Val-CV Main) | 63.72717% / 1.69249 | **+1.15518 [+0.18529, +2.36119]** | +0.00447 |
| `NeuroWeave` vs `S+M2 + B` (Prior Val-CV Highest) | 63.92818% / 1.69684 | **+0.95417 [+0.10594, +1.99826]** | +0.00012 |

- **Stage progression on `seed101`**: `A-only` = `64.81085%` NERL / `1.69365` VOI → `A→B` = **`64.88235%`** NERL / `1.69696` VOI (`8,931` detached small fragments, `349,475` detached voxels, `0` broken bridges).
- **Executed physical merge breakdown (`918` total merges = `892 TP / 25 FP / 1 unknown / 0 redundant`)**:
  - `short`: `857 TP / 25 FP / 1 unknown` (**97.17%** precision on known edges)
  - `long (R2+R3 + CPU fallback)`: **`29 TP / 0 FP` (100.0% precision)**
  - `bridge`: **`6 TP / 0 FP` (100.0% precision, 3 two-hop bridge chains)**

---

## 4. First-Principles Error Decomposition & Full Ablation Retrospective

### 4.1 Sequential Oracle Ceiling Audit (`base/val/seed100`)
To locate the true physical bottleneck behind the remaining **`33.72512 pp`** NERL gap from `NeuroWeave` (`66.27488%`) to `100%`, we ran an exact sequential oracle counterfactual across all `784,783` skeleton nodes and `412` GT neurons on `base/val/seed100` (`oracle_ceiling_audit.json`):

| Sequential Oracle Intervention | Marginal Gain (pp) | Cumulative NERL (%) | Share of Remaining Gap |
|---|---:|---:|---:|
| Baseline: `NeuroWeave` (`E13-v3 M2`) | — | 66.27488% | — |
| 1. Split all `21` impure/mixed positive labels | +1.73546 | 68.01035% | 5.1% |
| 2. Link large fragments (`≥10k` vox), distance `≤500 nm` | +2.86350 | 70.87384% | 8.5% |
| 3. Link large fragments (`≥10k` vox), `(500, 800] nm` | +1.64980 | 72.52364% | 4.9% |
| 4. Link large fragments (`≥10k` vox), `>800 nm` | +1.10948 | 73.63312% | 3.3% |
| 5. Link medium-small fragments (`1k–10k` vox) | +4.67174 | 78.30486% | 13.9% |
| 6. Link tiny fragments (`<1k` vox) | +5.04659 | 83.35145% | 15.0% |
| **7. Recover missing foreground (`46,793` zero-labeled nodes)** | **+16.64855** | **100.00000%** | **49.4% (#1 Bottleneck)** |

**Key scientific takeaway**: Nearly **half (49.4%)** of all remaining NERL loss—and `0.5121` out of `0.5135` (`99.7%`) of `VOI_merge`—comes from **skeleton nodes falling on predicted background (`0`)** along ultra-thin neurites. Even an omniscient post-hoc linker with zero false merges on frozen affinities is hard-capped at `83.35%`, and large-fragment linking alone (`≥10k`) has only `5.62 pp` remaining ceiling.

### 4.2 Systematic Validation Matrix & Negative Results (`base/val/seed100`)

| Exploration / Variant | Training Scope | Val NERL (%) ↑ | Val VOI ↓ | Δ vs `NeuroWeave` (pp) | Verdict & Diagnostic Insight |
|---|---|---:|---:|---:|---|
| `NeuroWeave-Base` (`GRN3+GASP`) | Base 5 cubes | 63.71958 | 1.80991 | -2.555 | Clean 5-cube baseline; submitted to NISB |
| `E1` *(Non-compliant Val-CV ref)* | Val 4-fold CV | 66.35259 | 1.66255 | +0.078 | Reference ceiling for old Val-CV pipeline (not deployed) |
| **`NeuroWeave` (`E13-v3 M2`, `seed5+R2R3`)** | Base + `seed5` | **66.27488** | **1.67965** | **0.000** | **Best compliant end-to-end model; selected & frozen for `seed101`** |
| `E13-v3 M2` (`seed5`, `CPU-long` only) | Base + `seed5` | 66.2248 | 1.68251 | -0.050 | `R2+R3` adds `+0.050 pp [+0.003, +0.112]` strictly positive |
| `E13-v3` Dual-Volume (`seed5+seed6`, best `M1`) | Base + `seed5,6` | 66.205 | **1.67135** | -0.070 | Adding `seed6` significantly lowered VOI (`95% CI < 0`), but NERL CI crossed 0 |
| `GapNet-3D` (`64×64×32` 3D verifier, fusion) | Base + `seed5,6` | 66.1423 | 1.67715 | -0.133 | `gap_only` doubled gated `R@P98` (`4.78%→9.11%`) & cut FM (`18→13`), but dropped NERL (`65.09%`) |
| Post-hoc Foreground Recovery (`seed5`) | Base + `seed5` | **66.37590** | **1.59288** | +0.101 `[-0.833, +0.659]` | First compliant model to beat Val-CV `E1` & cut VOI by `-0.087`, but NERL CI crossed 0 |
| Post-hoc Foreground Recovery (`seed5+6`) | Base + `seed5,6` | 66.30536 | 1.62340 | +0.030 `[+0.025, +0.036]` | Statistically positive but incremental (`+0.03 pp`) |
| Multi-Scale Curve Graph | Base + `seed5,6` | 65.71651 | 1.67562 | -0.558 | Candidate oracle `76.27%`, but frozen features couldn't rank true bridges into top-3k (`66.67%`) |
| **`grn3_train100` (100-vol, 5k steps, `erosion=2`)** | `train_100` (100 cubes) | **63.54096** | **1.80672** | **-2.734** (`-0.179` vs Base) | **`NO_GO`** — see root-cause analysis below |

- **Closed dead-end explorations (archived, not pursued further)**: E12 pixel-level local completion (`11.87%` NERL, `NO_GO`), `TouchEmbed`, `GapEmbed-v2`, `Exp 2 multitask L1`, `E6/E8/E9(c)/E10` global matching, and validation-set missing `S/M2` backfill (`+0.049 pp`).

### 4.3 Root-Cause Analysis: Why `grn3_train100` (5,000 Steps) Did Not Break Through
Full-volume native TTA8 + compact GASP evaluation of `grn3_train100` (`12.15B` voxels, `94/94` slabs verified, `784,783` skeleton nodes) gave **63.54096% NERL / 1.80672 VOI** (`-0.179 pp [-0.723, +0.130]` NERL and `-0.00319 [-0.00605, -0.00081]` VOI vs `NeuroWeave-Base`). Detailed neuron-level diagnosis (`train100_loss_audit.json`, `final_neuron_audit.json`) pinpointed three exact mechanisms:
1. **Unchanged label erosion preserved the exact same foreground blind spots**: `grn3_train100` retained `cfg.data.label_transform.erosion = 2`. Consequently, it missed `46,730` skeleton nodes vs `46,793` for `NeuroWeave-Base`—with **`46,546` shared misses (99.47% overlap)**, changing foreground loss by only `+0.015 pp`.
2. **Severe sensitivity to a single-node false merge**: While split loss improved by `+0.060 pp [+0.002, +0.139]`, false-merge loss worsened by `-0.254 pp`. A single label (`6308`) merged `2,005` nodes of neuron `266` with **1 single node** of neuron `411`, erasing neuron `266`'s entire ERL contribution (`-0.25175 pp` from one point!).
3. **Under-exposure to the 100-volume corpus**: `5,000` steps (`4,998` actual Adam updates at `lr = 1e-5`, `40,000` `128³` patches) exposed the network to only **`6.904%`** of the total voxel volume across the 100 `train_100` cubes (with replacement). Thus this result invalidates *short, low-LR, `erosion=2` fine-tuning*, not large-scale training itself.

---

## 5. Limitations, Reproducibility & Artifact Registry

### 5.1 Transparent Limitations
1. **Single-run variance**: Each submitted entry represents one frozen run sharing the same `GRN3` backbone. Reported 95% confidence intervals reflect within-volume neuron-level paired bootstrap (`2,000` draws) rather than multi-seed training variance.
2. **Historical `R2/R3` encoder weight loss**: During an unintended historical run cleanup on `2026-12-12` (`storage_cleanup_audit.json`), the original `R2` (`r2_metric_warm/checkpoint_latest.pt`) and `R3` (`r3_omniflow_warm/latest.pt`) encoder checkpoints were lost. Both full `seed101` prediction volumes, `NeuroWeave-Base` (`grn3_step5000.ckpt`), and `NeuroWeave`'s tabular/deployment linker artifacts (`M2.pkl`, `M2_deployment.npz`) are completely intact and archived on Hugging Face; however, exact end-to-end reproduction of `NeuroWeave`'s `R2/R3` feature extraction on *brand-new volumes* would require retraining `R2/R3` or using the `CPU-long` variant (`-0.050 pp` on `val/seed100`).

### 5.2 Public Hugging Face Artifact Registry
All verification volumes, unmodified official evaluation logs, and preserved model checkpoints are publicly hosted (no login required, verified on `https://huggingface.co` commit [`6390bcd9df7331401721c0164ef870ef1b285b7b`](https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101/commit/6390bcd9df7331401721c0164ef870ef1b285b7b)) at:  
**[https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101](https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101)**

| Artifact Path in Repo | Description | Size | SHA-256 |
|---|---|---:|---|
| `neuro_weave_base_seed101.zarr.zip` | Frozen `seed101` Zarr v2 (`ZipStore`) prediction — `NeuroWeave-Base` | 1,411,162,420 B (1.314 GiB) | `d085d461f0cc0fb7d29207480b3fa3e5eefe4dec980c08a8c89436378c1d7090` |
| `neuro_weave_seed101.zarr.zip` | Frozen `seed101` Zarr v2 (`ZipStore`) prediction — `NeuroWeave` | 1,404,389,773 B (1.308 GiB) | `b2bd8faca3557dc64c79af25dc1d43fb570bc9098ee6fafb8b71b487e9efa96d` |
| `official_eval_grn3_gasp_base.{txt,json}` | Unmodified `BANIS compute_metrics` stdout & JSON — `NeuroWeave-Base` | 682 B / 65,297 B | Verified (`SHA256SUMS.txt`) |
| `official_eval_e13v3_m2_seed5_r2r3.{txt,json}` | Unmodified `BANIS compute_metrics` stdout & JSON — `NeuroWeave` | 682 B / 64,959 B | Verified (`SHA256SUMS.txt`) |
| `checkpoints/neuroweave_base_grn3_step5000.ckpt` | Final 5-cube `MedNeXt-L GRN3` backbone checkpoint | 992,585,872 B (946.6 MiB) | `1f5d71ba7caabf2ea697bceb699615e3fff754873fa7b7f22eb2fe12221305ff` |
| `checkpoints/neuroweave_linker_e13v3_m2/M2.pkl` | Frozen `NeuroWeave` automated linker model (`seed5 + R2+R3`) | 15,231,180 B (14.5 MiB) | `9de5422cb394b9cb2d6ab065626ce06192ad17021a5aef6993aa6284fa29447b` |
| `checkpoints/neuroweave_linker_e13v3_m2/M2_deployment.npz` | Frozen deployment descriptor/calibration package | 4,366,742 B (4.2 MiB) | `f8e456ca3c5afa736a558f6574091d313431576fa61b377185298e4603629e2b` |
| `checkpoints/neuroweave_linker_e13v3_m2/{M2_fit,contract,e13_v3_report}.json` | Linker fit summary, frozen contract, and validation report | 3,639 / 2,040 / 57,643 B | Verified (`SHA256SUMS.txt`) |
| `checkpoints/ablations/grn3_train100_step5000.ckpt` | 100-cube ablation backbone checkpoint (`NO_GO` record) | 992,586,064 B (946.6 MiB) | `b849027337c86fada85778d1425e7d9c842e2f645f1a07d6d0120434fabc1aec` |

*(Raw little-endian `uint16` full-volume label stream SHA-256 across all `12,150,000,000` voxels: `NeuroWeave-Base` = `2869ccf46cfc18d9f9dcb557a10bf934b37f162d51ab03e13c8f923aee19459f`; `NeuroWeave` = `3959c61ffbde1201bfe6c390e52ac641400ea3f6896fb958ce2e8255e0d845ec`.)*

---

## 6. Recommendations for Future Work (If Reopened)

Based on the quantitative oracle decomposition (`16.65 pp` missing foreground + `9.72 pp` small-fragment linking), any future push toward **70%+ NERL** on NISB should prioritize three high-leverage directions:
1. **Thin-neurite foreground preservation (`erosion = 1` or `0` + foreground-weighted/clDice loss)**: Directly attack the `49.4%` background-miss bottleneck where `erosion = 2` erases 4–6 voxel axons during training.
2. **High-coverage, higher-LR scaling on `train_100` (`≥ 20k–50k` steps, `lr = 3e-5–1e-4`, `context160` FOV)**: Ensure genuine multi-epoch coverage of `train_100` rather than `6.9%` exposure, coupled with larger receptive fields to suppress single-voxel false merges.
3. **Multi-backbone affinity ensembling + foreground-preserving decoding**: Ensemble `GRN3` (`erosion=2` merge-safe) with `thin-aware` (`erosion=1` recall-rich) affinities before GASP, then stack compliant foreground recovery and multi-scale linking on top.
