# NeuroWeave: Global Response Normalized 3D Affinity Segmentation & Zero-Leakage Multi-Scale Topology Linking for NISB

[![Hugging Face Archive](https://img.shields.io/badge/HuggingFace-Predictions%20%26%20Weights-yellow)](https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, evaluation receipts, and technical report for **NeuroWeave** and **NeuroWeave-Base** on the **Neuron Instance Segmentation Benchmark (NISB)** (`base/test/seed101`, $3000 \times 3000 \times 1350$ voxels at $9 \times 9 \times 20\text{ nm}$).

- **Author:** Shiteng Lu, University of Electronic Science and Technology of China (UESTC) (`simonlu0306@gmail.com`)
- **Public Verification Volumes & Model Checkpoints (Hugging Face):** https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101
- **Technical Report:** [`report/NeuroWeave_Technical_Report_20261215.md`](report/NeuroWeave_Technical_Report_20261215.md) | LaTeX source: [`report/main.tex`](report/main.tex)

---

## Headline Results on Official `base/test/seed101`

All numbers below are computed directly in RAM using the unmodified official `BANIS` scorer (`StructuralNeurobiologyLab/banis` `compute_metrics`, `funlib.evaluate`) on all **416 GT neurons / 791,035 skeleton nodes** of `base/test/seed101`:

| Method | Training Data | Runs | NERL (%) ↑ | VOI ↓ | VOI_split | VOI_merge | Splits / Non-0 Mergers |
|---|---|---:|---:|---:|---:|---:|---:|
| BANIS-S (NISB leaderboard) | Base (5 cubes) | 5 | 24.4 ± 1.4 | 3.46 ± 0.05 | — | — | — |
| BANIS-L (NISB leaderboard) | Base (5 cubes) | 5 | 43.0 ± 1.9 | 2.35 | — | — | — |
| PyTorch Connectomics (NISB leaderboard) | Base (5 cubes) | 3 | 59.6 ± 1.1 | 1.91 ± 0.12 | — | — | — |
| **NeuroWeave-Base (Ours)** | Base (5 cubes, Base init) | 1 | **62.4788** | **1.8346** | 1.3072 | 0.5274 | 1,424 / 38 |
| **NeuroWeave (Ours)** | Base + `train_100/seed5` | 1 | **64.8824** | **1.6970** | 1.1690 | 0.5279 | 1,430 / 38 |

### Statistical Significance & Merge Precision (`base/test/seed101`)
- **NeuroWeave vs. NeuroWeave-Base** (2,000-draw neuron-level paired bootstrap, `seed=20261126`):
  - **ΔNERL = +2.40349 pp** `[+2.01414, +2.80986]`
  - **ΔVOI = −0.13764** `[−0.15034, −0.12660]`
- **Physical merges executed (`918` total):** `892 TP / 25 FP / 1 unknown / 0 redundant`, `0` broken bridges:
  - Short-range (`S + M2` + fallback): `857 TP / 25 FP` (**97.17%** precision)
  - Long-range (`R2 + R3` + CPU fallback): **`29 TP / 0 FP` (100.0% precision)**
  - Protected 2-hop bridges: **`6 TP / 0 FP` (100.0% precision)**
- **Anti-leakage compliance:** `validation_fit_used = false`, `secondary_test_tuning = false`, `read_only_GT_opens = 1`.

---

## First-Principles Error Ceiling Audit (`base/val/seed100`)

Sequential oracle decomposition across all `784,783` skeleton nodes of `base/val/seed100` starting from **NeuroWeave** (`66.27%` NERL) reveals why post-hoc graph linkers on frozen 5-cube affinities saturate:

| Sequential Oracle Step | ΔNERL (pp) | Share of Remaining 33.73 pp Gap | Cumulative NERL |
|---|---:|---:|---:|
| 1. Split impure positive labels (21 mixed) | +1.74 | 5.1% | 68.01% |
| 2. Link large fragments (≥10k vox), ≤500 nm | +2.86 | 8.5% | 70.87% |
| 3. Link large fragments (≥10k vox), (500, 800] nm | +1.65 | 4.9% | 72.52% |
| 4. Link large fragments (≥10k vox), >800 nm | +1.11 | 3.3% | 73.63% |
| 5. Link small fragments (1k–10k vox) | +4.67 | 13.9% | 78.30% |
| 6. Link tiny fragments (<1k vox) | +5.05 | 15.0% | 83.35% |
| **7. Recover missing foreground (46,793 zero nodes)** | **+16.65** | **49.4%** | **100.00%** |

Controlled negative results (including dual-volume `seed5+seed6` linking, `GapNet-3D`, post-hoc foreground recovery, multi-scale curve graphs, and 5,000-step 100-volume fine-tuning `grn3_train100`) are documented in full in [`report/NeuroWeave_Technical_Report_20261215.md`](report/NeuroWeave_Technical_Report_20261215.md).

---

## Repository Structure

```text
NeuroWeave/
├── neuroweave/
│   ├── stage1_backbone/       # MedNeXt-L + zero-init GRN3, TTA8+GASP inference, train100 ablation
│   ├── stage2_linker/
│   │   ├── e13v3/             # Zero-leakage multi-scale linker & split correction (E13-v3 M2)
│   │   ├── frozen_eval/       # Cryptographically sealed single-shot seed101 evaluation harness
│   │   ├── long_range/        # Long-range non-affinity descriptors (R2+R3) & CPU fallback
│   │   └── unseen_candidates/ # Unseen-volume (seed5/seed6) supervoxel candidate generation
│   ├── ablations/
│   │   ├── gapnet3d/          # 3D gap verifier (GapNet-3D) ablation
│   │   └── oracle_audit/      # Sequential oracle decomposition & neuron-level diagnostics
│   └── evaluation/            # Zarr ZipStore verification exporter, official BANIS receipts, SHA256SUMS
└── report/                    # Full Technical Report (LaTeX + Markdown + BibTeX)
```

---

## Independent Verification of Frozen `seed101` Predictions

Both frozen 3D prediction volumes (`(3000, 3000, 1350)`, `uint16`, `xyz`, `[9, 9, 20] nm`) are hosted on Hugging Face as directly readable `ZIP_STORED` Zarr v2 archives (no token required):

```python
import zarr
from banis.metrics import compute_metrics

# Download from https://huggingface.co/datasets/SimonLu0306/nisb-neuroweave-seed101
pred = zarr.open(zarr.ZipStore("neuro_weave_seed101.zarr.zip", mode="r"), mode="r")[:]
metrics = compute_metrics(pred, "/path/to/nisb/base/test/seed101/skeleton.pkl")
print(metrics["nerl"], metrics["voi"])
```

## Disclosure & Reproducibility Notes

1. **Public initialization:** Both entries initialize MedNeXt-L from the publicly released PyTorch Connectomics NISB Base checkpoint (`base_banis+_seed42.ckpt`, trained strictly on `base/train/seed0--seed4`).
2. **Preserved weights vs. historical R2/R3 encoders:** The full Stage-1 backbone checkpoint (`neuroweave_base_grn3_step5000.ckpt`), Stage-2 frozen linker package (`M2.pkl`, `M2_deployment.npz`), and `grn3_train100_step5000.ckpt` ablation are archived on Hugging Face with SHA-256 verification. Historical `R2`/`R3` encoder checkpoints were lost during a December 12, 2026 cleanup; running Stage 2 on brand-new volumes therefore requires retraining `R2`/`R3` or using the built-in deterministic `CPU-long` fallback (`-0.050 pp` on `val/seed100`).

## Citation

```bibtex
@techreport{lu2026neuroweave,
  title       = {NeuroWeave: Global Response Normalized 3D Affinity Segmentation and Zero-Leakage Multi-Scale Topology Linking for NISB},
  author      = {Lu, Shiteng},
  institution = {University of Electronic Science and Technology of China (UESTC)},
  year        = {2026},
  month       = {December},
  url         = {https://github.com/UESTC-Simon/NeuroWeave}
}
```
