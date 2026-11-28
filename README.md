# LeafFormer: CNN–Transformer Fusion and Parameter Efficiency

Official code and reproducibility records for the manuscript:

> **Evaluating CNN–Transformer fusion and parameter efficiency in LeafFormer for leaf condition classification**
> Bao Phung<sup>a</sup>, Vo Duy Nhat<sup>b</sup>, and Tien Do Minh<sup>a,\*</sup>
> <sup>a</sup> Faculty of Information Technology, Ho Chi Minh City University of Industry and Trade, Vietnam
> <sup>b</sup> Ho Chi Minh City University of Technology (HUTECH), Vietnam
> <sup>\*</sup> Corresponding author: `tiendm@huit.edu.vn`

---

## Overview

This study extends the ICEBA2026 Paper 273 LeafFormer conference study under a unified internal evaluation protocol across **8,370 reviewed leaf images** from **12 classes** (guava, mango, and pomelo: 5,859 training, 1,258 validation, and 1,253 test images):

- **18 validation-selected checkpoints** trained from scratch across 3 seeds (`42`, `123`, `2026`): 5 base configurations (Adaptive NoKD, Fixed Equal, Concat, MobileNetV3-Large, EfficientNetV2-S) plus 3 same-seed matched Knowledge Distillation (KD) students.
- **Paired bootstrap uncertainty intervals** (2,000 paired resamples, NumPy PCG64, seed `20261015`) for primary fusion comparisons (`Adaptive - Fixed`, `Adaptive - Concat`) and secondary KD comparison (`KD - NoKD`).
- **LIME localization analysis** on all 3 current Adaptive checkpoints across 188 images with nonempty reviewed reference regions, compared against 20 area-matched random control masks per image.
- **Forward GFLOPs and CUDA-event inference latency** benchmarked under a uniform FP32 batch-size-1 protocol (100 warm-up forwards, 1,000 timed forwards) across 7 checkpoints.

---

## Summary of Reported Results

### 1. Classification Performance and Parameter Count (1,253 Test Images, Mean ± Sample SD over 3 Seeds)

| Configuration | Parameters | Accuracy (%) | Macro F1 (%) |
| --- | ---: | :---: | :---: |
| Adaptive NoKD | 1,589,948 | 94.41 ± 0.65 | 93.85 ± 0.63 |
| Fixed Equal | 1,589,436 | 94.12 ± 0.30 | 93.46 ± 0.31 |
| Concat | 1,590,972 | 93.99 ± 0.38 | 93.01 ± 0.71 |
| MobileNetV3-Large | 4,217,404 | 87.98 ± 6.34 | 86.98 ± 7.03 |
| EfficientNetV2-S | 20,192,860 | 95.45 ± 0.37 | 95.02 ± 0.38 |
| Adaptive KD | 1,589,948 | 93.72 ± 0.28 | 92.93 ± 0.43 |

### 2. Prespecified Paired Macro F1 Comparisons (95% Conditional Resampling Intervals)

| Comparison | Role | Δ Macro F1 (pp) | 95% Interval (pp) |
| --- | --- | ---: | :---: |
| Adaptive NoKD − Fixed Equal | Primary | +0.39 | [−0.38, 1.17] |
| Adaptive NoKD − Concat | Primary | +0.84 | [−0.07, 1.78] |
| Adaptive KD − Adaptive NoKD | Secondary | −0.92 | [−1.78, −0.13] |

### 3. LIME Spatial Overlap (188 Primary Images with Nonempty References) & Inference Cost

- **LIME (3 Adaptive checkpoints, seed mean):** IoU = `0.2462` vs `0.0760` (area-matched controls); Dice = `0.3485` vs `0.1305`.
- **Inference cost (RTX 3050 Ti Laptop GPU, batch 1, FP32, TF32 off):** Adaptive uses `0.662` counted GFLOPs with median latency `8.22–9.14 ms` (`p95`: `12.13–14.81 ms`), compared with `5.697` GFLOPs and `15.84 ms` median latency for EfficientNetV2-S.

---

## Repository Structure

```text
leafformer-q3/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── architecture/
│   │   ├── leafformer_locked_architecture.py   # Shared encoder (IR + SE + LFLG), CNN & Transformer branches
│   │   └── controlled_fusion.py                # Adaptive gate (512 weights), Fixed Equal (0.5/0.5), Concat (256-D)
│   ├── training/
│   │   ├── cache_primitives.py                 # EXIF transposition, RGB, aspect-ratio bicubic letterbox 224x224
│   │   ├── controlled_training_components.py   # Label-smoothing CE (eps=0.1) + main & auxiliary losses
│   │   ├── training_rules.py                   # Optimizer, CosineAnnealingLR, validation macro-F1 selection rule
│   │   ├── kaggle_controlled_trainer.py        # Controlled training script for 5 base configurations x 3 seeds
│   │   ├── kd_objective_kaggle.py              # Additive matched KD objective (T=4, coeff=0.45)
│   │   ├── kd_reference_math.py                # Reference KL divergence math check
│   │   ├── kd_parent_loading_kaggle.py         # Same-seed frozen EfficientNetV2-S teacher loading
│   │   ├── kd_epoch_kaggle.py                  # Matched KD epoch loop
│   │   ├── kd_fit_contract.py                  # Matched KD protocol contract
│   │   └── kaggle_kd_full_fit.py               # Matched KD training entry point
│   ├── evaluation/
│   │   ├── paired_metrics.py                   # Macro F1 & 2,000 paired bootstrap resampling intervals
│   │   └── analyze_internal_evaluation18_r1.py # 18-checkpoint evaluation and summary aggregation
│   └── xai_and_benchmark/
│       ├── run_supplement.py                   # LIME localization across 3 Adaptive checkpoints & 20 controls
│       ├── evaluate_lime_leaf_roi.py           # Full-frame and leaf-restricted LIME IoU / Dice evaluation
│       ├── run_local_inference.py              # Counted forward GFLOPs & CUDA-event latency benchmark
│       └── JEI_supplement_r1.ipynb             # Kaggle notebook for LIME & inference benchmark execution
├── configs/
│   ├── ENVIRONMENT_LOCK.json                   # Training software/hardware environment lock
│   ├── EXPERIMENT_RELEASE.json                 # Base 15-run controlled experiment specification
│   └── KD_PROTOCOL.json                        # Matched KD experiment specification
└── results/
    ├── class_distribution.csv                  # Table 1: 12-class train/validation/test split counts
    ├── classification_18_checkpoints.csv       # Table 7: All 18 checkpoint results by seed
    ├── paired_comparisons.csv                  # Table 3: Three prespecified paired macro F1 comparisons
    ├── lime_summary.json                       # Table 5: Kaggle LIME overlap summary across 3 Adaptive seeds
    └── inference_benchmarks/                   # Table 6: Per-checkpoint GFLOPs & CUDA-event latency logs
```

---

## Data Sources and Attribution

The study dataset (8,370 reviewed images across 12 classes) was reconciled from the public field-collected datasets created and maintained by **Tran Van Trung and Vo Duy Nhat**:

- **GMP-Leaf12 (Kaggle):** https://www.kaggle.com/datasets/trung272004/data-leaf-disease-detection-15k (CC BY 4.0)
- **Leaf Disease Detection Dataset (Kaggle):** https://www.kaggle.com/datasets/trungbebong2704/leaf-disease-detection-ds/versions/1

Image redistribution follows the license and terms of each original source. Full checkpoints and study records are available upon reasonable request to the corresponding author (`tiendm@huit.edu.vn`).

## Related Repositories

- [LeafFormer ICEBA 2026 overview](https://github.com/vonhat204/leafformer)
- [Historical ICEBA 2026 GMP-Leaf12 benchmark](https://github.com/tranvantrung27/GMP-Leaf12-Benchmark)
- [LeafFormer Q2 data curation roadmap](https://github.com/vonhat204/leafformer-q2)

## License

The source code in this repository is released under the [MIT License](LICENSE).
