# CoSyn-YOLO (`CoSyn_YOLO26`)

**Lightweight CoSyn-YOLO for 4K transport unit identification in port scenes**

[![Status](https://img.shields.io/badge/Status-Under%20Review%20(Scientific%20Reports)-orange)](#release-plan)
[![Code](https://img.shields.io/badge/Code-Release%20Upon%20Acceptance-blue)](#release-plan)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Ultralytics%208.4.7%20%7C%20NCNN-2E7D57)](#overview)
[![Edge](https://img.shields.io/badge/Edge%20Hardware-Raspberry%20Pi%203B%20(%3C189%20MB)-0077B6)](#raspberry-pi-3b-edge-results)
[![Dataset](https://img.shields.io/badge/Dataset-TRUDI%204K%20(BMVC%202025)-5E548E)](https://github.com/egulsoylu/trudi)

**Authors:** Jingwen Qu<sup>1,+</sup> and Peng Xu<sup>2,+,*</sup>  
<sup>1</sup> School of Finance and Tourism, Chongqing Polytechnic University of Engineering, Chongqing, 402260, China  
<sup>2</sup> Independent Researcher, Chongqing, China  
<sup>+</sup> Equal contribution · <sup>*</sup> Corresponding author: `xupeng9702@gmail.com`

> **Repository Status:** This manuscript is currently under peer review at *Scientific Reports*. Upon acceptance, all PyTorch modules, training/export scripts, SHA-256 dataset split manifests, frozen evaluation logs, quantized NCNN weights, and the native C++ Raspberry Pi 3B deployment engine will be made publicly available in this repository.

---

## Overview

Automated visual identification of intermodal transport units (`container`, `tank_container`, `trailer`) and their 11-character **ISO 6346** / **EN 13044 ILU** codes in wide-field 4K port scenes faces an acute multi-scale conflict: **82.8%** of all 3,056 annotated test marking boxes (**33.4%** of the 404 checksum-valid target codes) occupy less than **0.05%** of the frame area.

Exploiting physical **unit–marking containment**, **CoSyn-YOLO** delivers a lightweight, deployable 4K edge identification framework on a **1 GB Raspberry Pi 3 Model B (`< 189 MB` peak RAM)**:

1. **Dual-Stream Collaborative Detector (`CoSyn-YOLO`, 2.79M params, 6.62 GFLOPs):** Decouples meter-scale equipment (`Macro`, $P_3$–$P_5$) and tiny markings (`Micro`, $P_3$–$P_4$, omitting stride-32 $P_5$) with deploy-time foldable shallow detail transfer (**`FastSPDConv`**, exact FP32 equivalence $\max|\Delta|<10^{-6}$, 2.25× MAC reduction vs. stride-2 3×3 Conv) and box-union-supervised equipment-prior stop-gradient modulation (**`PGS2M`**). Converting SiLU to HardSwish during 80-epoch AdamW fine-tuning preserves full FP32 accuracy (`0.4777` vs. `0.4774` mAP@0.50) while cutting Raspberry Pi 3B INT8 per-pass latency by **26.7%** (`1,028.3 → 753.6 ms`).
2. **Single-Weight Equipment-Guided Adaptive 4K Refocusing (`EGAR`):** Uses Macro detections from Pass 1 as spatial constraints to focus selective 4K inference (`1-Montage` / `4-Crops`) while reusing the **identical quantized detector weights**. Across five lightweight YOLO detectors (`YOLOv8n`, `YOLO11n`, `YOLO26n`, `YOLO26n*`, `CoSyn-YOLO`), `EGAR` beats `5.00×` blind `SAHI` tiling by **`+4.82` to `+7.69 pp` mAP@0.50** with **21.6%–25.2% fewer forward passes**.
3. **End-to-End Raspberry Pi 3B Deployment & Offline Geometric Error Analysis:** Combines INT8 `CoSyn-YOLO` (2.55 MB, `98.42%` FP32 retention) with lossless 63-character FP32 `PP-OCRv4` (21.1 MB RAM) and ISO 6346 / EN 13044 modulo-11 verification natively in C++ (`NCNN` + `libjpeg-turbo`), raising exact-code F1 from **26.37% → 40.29%** (`36.80%` at `4.94 s` ground median latency in balanced mode). A controlled offline diagnostic over all 404 targets further reveals that **oblique aerial perspective distortion**—not axis-aligned localization—is the dominant remaining OCR bottleneck (**33.66% → 73.51%**, `+62.84 pp` on aerial `LKWA` trailers, **2.46-fold** fewer OCR passes).

---

## Quantitative Benchmarks (TRUDI 4K)

### 1. Validation Comparison & Controlled Single-Factor Ablation (`TRUDI val`, 147 images, 8,944 boxes, `640×640`)

| Model / Ablation Variant | Params (M) | GFLOPs | mAP@0.50 | mAP@0.50:0.95 | Macro AP@0.50 | Micro AP@0.50 | `id_text` AP@0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26n` (NMS-free baseline) | 2.51 | 5.78 | 0.4408 | 0.2978 | 0.5523 | 0.2737 | 0.1937 |
| `YOLO11n` | 2.59 | 6.44 | 0.4457 | 0.3050 | 0.5578 | 0.2776 | 0.1920 |
| `YOLOv8n` | 3.01 | 8.20 | 0.4635 | 0.3144 | 0.5825 | 0.2849 | 0.1962 |
| `YOLO26n*` (CP + HardSwish FT + KD) | 2.51 | 5.78 | 0.4562 | 0.3058 | 0.5675 | 0.2893 | 0.2092 |
| `YOLO26n` + Unit Copy-Paste (CP) | 2.51 | 5.78 | 0.4474 | 0.3060 | 0.5536 | 0.2881 | 0.2072 |
| `YOLO26n` + Dual-Stream Head only | 2.62 | 5.72 | 0.4404 | 0.2881 | 0.5175 | 0.3248 | 0.2167 |
| `+ FastSPDConv` only | 2.77 | 6.51 | 0.4499 | 0.2968 | 0.5328 | 0.3257 | 0.2161 |
| `+ PGS2M` only (detached) | 2.78 | 6.49 | 0.4490 | 0.2936 | 0.5340 | 0.3213 | 0.2174 |
| `+ FastSPDConv & PGS2M` (w/o `sg`) | 2.79 | 6.62 | 0.4521 | 0.2962 | 0.5390 | 0.3219 | 0.2105 |
| `+ FastSPDConv & PGS2M` (detached) | 2.79 | 6.62 | 0.4489 | 0.2958 | 0.5332 | 0.3224 | 0.2169 |
| `+ Unit Copy-Paste` (SiLU, 150 ep) | 2.79 | 6.62 | 0.4611 | 0.3094 | 0.5437 | 0.3372 | 0.2318 |
| `+ 80-ep AdamW FT` (SiLU control) | 2.79 | 6.62 | 0.4774 | **0.3208** | 0.5546 | **0.3617** | **0.2536** |
| **`CoSyn-YOLO` (HardSwish FT, Deployed)** | **2.79** | **6.62** | **0.4777** | 0.3149 | **0.5581** | 0.3572 | 0.2462 |

> *Post-training INT8 quantization on NCNN (`2.55 MB`) retains **98.42%** of FP32 accuracy (`0.4672` vs. `0.4747` mAP@0.50), with physical Raspberry Pi 3B ARMv7 parity within `|ΔmAP@0.50| ≤ 0.0044` against x86_64 NCNN.*

### 2. Cross-Family 4K Refocusing Benchmarks (`TRUDI test`, 145 unseen 4K images, 7,927 boxes)

| Detector | Refocusing Mode | Passes | mAP@0.50 | mAP@0.50:0.95 | Macro AP@0.50 | Micro AP@0.50 | `id_text` AP@0.50 | ID Rec@0.50 (806) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n` (NMS, 8.20G) | `SAHI 2×2` | 5.00× | 0.5668 | 0.3839 | 0.7073 | 0.3560 | 0.2640 | 64.76% |
| `YOLOv8n` (NMS, 8.20G) | `EGAR 4-Crops` | 3.92× | **0.6437** | **0.4487** | **0.7631** | 0.4646 | 0.3424 | 70.22% |
| `YOLO11n` (NMS, 6.44G) | `SAHI 2×2` | 5.00× | 0.5656 | 0.3857 | 0.7144 | 0.3422 | 0.2568 | 65.26% |
| `YOLO11n` (NMS, 6.44G) | `EGAR 4-Crops` | 3.82× | 0.6232 | 0.4280 | 0.7382 | 0.4506 | 0.3361 | **72.33%** |
| `YOLO26n` | `SAHI 2×2` | 5.00× | 0.5598 | 0.3783 | 0.7101 | 0.3344 | 0.2586 | 61.79% |
| `YOLO26n` | `EGAR 4-Crops` | 3.78× | 0.6080 | 0.4160 | 0.7185 | 0.4422 | 0.3346 | 64.52% |
| `YOLO26n*` | `EGAR 4-Crops` | 3.74× | 0.5976 | 0.4042 | 0.7019 | 0.4410 | 0.3480 | 67.49% |
| `CoSyn-YOLO` | `Single (640)` | 1.00× | 0.4655 | 0.3146 | 0.5504 | 0.3381 | 0.2553 | 49.63% |
| `CoSyn-YOLO` | `EGAR 1-Montage` | 1.92× | 0.5280 | 0.3491 | 0.6282 | 0.3778 | 0.2791 | 59.43% |
| `CoSyn-YOLO` | `SAHI 2×2` | 5.00× | 0.5687 | 0.3729 | 0.6719 | 0.4140 | 0.3170 | 67.49% |
| **`CoSyn-YOLO`** | **`EGAR 4-Crops`** | **3.79×** | 0.6327 | 0.4212 | 0.7188 | **0.5036** | **0.4092** | 71.22% |

### 3. Native Raspberry Pi 3B End-to-End Results (`N = 145` unseen 4K frames, 404 valid targets, 2 threads) {#raspberry-pi-3b-edge-results}

| Pipeline Configuration | Max-F1 (`-0.80`) P / R / F1 | Poly-Parent F1 (402 Unique) | High-Prec (`-0.35`) P / F1 | Ground (`N=70`) F1 / Med Time | Aerial (`N=75`) Med Time | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26n*` (Single, Baseline) | 73.0 / 16.1 / 26.37% | 22.72% | 87.5% / 26.47% | 36.1% / 2.54 s | 10.66 s | 159 MB |
| **`CoSyn-YOLO + EGAR` (`1-Montage`)** | **73.9 / 24.5 / 36.80%** | **34.94%** | **82.1% / 34.12%** | **55.9% / 4.94 s** | **15.92 s** | **185 MB** |
| **`CoSyn-YOLO + EGAR` (`4-Crops`)** | **75.5 / 27.5 / 40.29%** | **35.21%** | **85.7% / 39.01%** | **60.2% / 8.22 s** | **20.81 s** | **189 MB** |

### 4. Offline Diagnostic Crop-Geometry Evaluation (Ground-Truth Polygons, Same 404 Targets)

| Stratum | `N` (Imgs) | Axis-Aligned Exact | 4-Point Rectified | Gain [Image-Clustered 95% CI] | Mean OCR Runs (Reduction) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All Valid Targets** | 404 (103) | 33.66% | **73.51%** | **+39.85 pp** `[+31.1, +48.8]` (`p < 0.0002`) | `3.29 → 1.34` (**2.46×**) |
| ISO 6346 `U` Containers | 221 (49) | 46.15% | **66.97%** | +20.81 pp `[+11.4, +30.7]` (`p < 0.0002`) | `2.47 → 1.24` (1.99×) |
| **EN 13044 `LKWA` Trailers** | 183 (56) | 18.58% | **81.42%** | **+62.84 pp** `[+52.1, +73.2]` (`p < 0.0002`) | `4.28 → 1.46` (**2.93×**) |
| Ground / Aerial | 105 / 299 | 61.0% / 24.1% | **69.5% / 74.9%** | +8.6 pp (`p = 0.140`) / **+50.8 pp** (`p < 0.0002`) | `1.36×` / **2.78×** |

---

## Repository Structure (Planned Public Release)

```text
CoSyn_YOLO26/
├── configs/                  # Dual-stream CoSyn-YOLO & ablation YAML architectures (cosyn26n_v2.yaml, etc.)
├── src/                      # PyTorch modules (FastSPDConv, PGS2M, CoSynDetect) & containment losses
├── scripts/                  # Training, unit-level copy-paste, strict 1-to-1 EGAR eval, NCNN export, 404 diagnostic
├── pi3b_edge/                # Native C++ ARMv7 NEON engine (libjpeg-turbo + NCNN + 63-char PP-OCRv4 + mod-11)
└── runs/eng_eval/            # Frozen split manifest, verified ablation JSONs, and Raspberry Pi 3B JSONL logs
```

---

## Release Plan

All code, manifests, weights, and frozen evaluation scripts will be released publicly upon acceptance:

- [ ] `CoSyn-YOLO` PyTorch modules (`FastSPDConv`, `PGS2M`, `CoSynDetect`), YAML configs, and training scripts
- [ ] TRUDI LabelMe conversion script, SHA-256 split manifest, unit-level copy-paste generator, and strict 1-to-1 `EGAR` evaluator
- [ ] NCNN export pipeline (exact `FastSPDConv` folding, percentile INT8 calibration, and lossless 63-character `PP-OCRv4` projection slicing)
- [ ] Native C++ ARMv7 NEON end-to-end engine (`libjpeg-turbo` + `NCNN` + modulo-11 verification) for Raspberry Pi 3B
- [ ] Offline diagnostic 4-point polygon rectification and image-clustered bootstrap evaluation script

---

## Dataset

All experiments use the public **TRUDI** 4K multi-perspective port dataset (733 images; 38,287 five-class boxes parsed from released LabelMe annotations):

- E. Gülsoylu et al., *"TRUDI and TITUS: A Multi-Perspective Dataset and A Three-Stage Recognition System for Transportation Unit Identification,"* BMVC 2025. [[GitHub]](https://github.com/egulsoylu/trudi)

---

## Citation

```bibtex
@article{qu2026cosynyolo,
  title   = {Lightweight CoSyn-YOLO for 4K transport unit identification in port scenes},
  author  = {Qu, Jingwen and Xu, Peng},
  journal = {Scientific Reports},
  year    = {2026},
  url     = {https://github.com/xu-peng-7/CoSyn_YOLO26},
  note    = {Under review}
}
```

---

## Acknowledgements

We thank the maintainers of **TRUDI**, **Ultralytics YOLO**, **Tencent NCNN**, and **PaddleOCR** for making their datasets and open-source toolkits publicly available.

---

## Contact

For questions regarding the manuscript, code release, or Raspberry Pi 3B deployment, please contact the corresponding author: **Peng Xu** (`xupeng9702@gmail.com`).
