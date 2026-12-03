# CoSyn-YOLO

**Lightweight CoSyn-YOLO for 4K transport unit identification in port scenes**

[![Status](https://img.shields.io/badge/Status-Under%20Review%20(Scientific%20Reports)-orange)](#release-plan)
[![Code](https://img.shields.io/badge/Code-Release%20Upon%20Acceptance-blue)](#release-plan)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Ultralytics%208.4.7%20%7C%20NCNN-2E7D57)](#overview)
[![Edge](https://img.shields.io/badge/Edge%20Hardware-Raspberry%20Pi%203B%20(%3C189%20MB)-0077B6)](#3-native-raspberry-pi-3b-end-to-end-results)
[![Benchmark](https://img.shields.io/badge/Benchmark-TRUDI%204K%20(BMVC%202025)-5E548E)](https://github.com/egulsoylu/trudi)

**Authors:** Jingwen Qu<sup>1,+</sup> and Peng Xu<sup>2,+,*</sup>  
<sup>1</sup> School of Finance and Tourism, Chongqing Polytechnic University of Engineering, Chongqing, 402260, China  
<sup>2</sup> Independent Researcher, Chongqing, China  
<sup>+</sup> Equal contribution · <sup>*</sup> Corresponding author: `xupeng9702@gmail.com`

> **Repository Status:** This manuscript is submitted to *Scientific Reports*. Upon acceptance, all PyTorch modules, YAML architectures, training and NCNN export scripts, dataset split manifests, quantized weights, and the native C++ Raspberry Pi 3B deployment engine will be released publicly in this repository (`https://github.com/xu-peng-7/CoSyn-YOLO`).

---

## Overview

Reading tiny painted identification codes (ISO 6346 / EN 13044 ILU) on large transport units (`container`, `tank_container`, `trailer`) from wide-angle 4K cameras is challenging on low-cost edge hardware: shrinking a 4K image blurs small letters, while fixed grid tiling wastes compute scanning empty roads and sky.

Starting from one simple physical principle—**every identification code sits directly on a transport unit**—**CoSyn-YOLO** provides a compact end-to-end edge identification framework verified natively in C++ on a **1 GB Raspberry Pi 3 Model B (`< 189 MB` peak RAM)**:

1. **Dual-Stream Detector (`CoSyn-YOLO`, 2.79M params, 6.62 GFLOPs):** Separates large-carrier (`Macro`, $P_3$–$P_5$) and tiny-code (`Micro`, $P_3$–$P_4$) detection into dedicated paths using two lightweight modules:
   - **`FastSPDConv`**: Transfers sharp early-layer ($P_2$) strokes into the Micro path and algebraically folds into a single stride-2 $2\times 2$ convolution at deployment (exact FP32 equivalence $\max|\Delta|<10^{-6}$, zero slicing overhead, 55.6% fewer MACs than stride-2 $3\times 3$ Conv).
   - **`PGS2M`**: Uses Macro equipment features to guide the Micro path one-way via stop-gradient modulation, suppressing yard background clutter without destabilizing vehicle detection.
   - Converting SiLU to HardSwish during fine-tuning preserves FP32 accuracy (`0.4777` vs. `0.4774` mAP@0.50) while enabling ARMv7 INT8 operator fusion that cuts Raspberry Pi 3B detector latency by **26.7%** (`1,028.3 → 753.6 ms/pass`).
2. **Single-Weight Selective 4K Zooming (`EGAR`):** Uses first-pass Macro detections to zoom only into equipment clusters while reusing the **exact same quantized weights** (`1-Montage` or `4-Crops`) and linking each code to its owning unit via IoA ($\ge 0.40$). Across five lightweight YOLO detectors, `EGAR` beats `5.00×` uniform `SAHI` tiling by **`+4.82` to `+7.69 pp` mAP@0.50** with **21.6%–25.2% fewer passes**.
3. **Compact Edge OCR & 4-Point Perspective Rectification:** Combines INT8 `CoSyn-YOLO` (`2.55 MB`, `98.42%` FP32 retention), vocabulary-trimmed 63-character FP32 `PP-OCRv4` (`21.1 MB` RAM, `-99.05%` output-layer FLOPs), and ISO 6346 / EN 13044 modulo-11 check-digit verification natively in C++ (`NCNN` + `libjpeg-turbo`), lifting Raspberry Pi 3B exact-code F1 from **26.37% → 40.29%** (`36.80%` at `4.94 s` ground median latency in balanced mode). For slanted aerial codes, adding **4-point perspective rectification** prior to OCR lifts exact recognition accuracy on the 404 target polygons from **33.66% → 73.51%** (`+39.85 pp`, `p < 0.0002`) while cutting OCR calls by **2.46×** (`-58.7%` per-crop CPU latency).

---

## Benchmarks (Public 4K TRUDI Port Dataset)

### 1. Validation Comparison & Ablation (`TRUDI val`, 147 images, 8,944 boxes, `640×640`)

| Method / Variant | Params (M) | GFLOPs | mAP@0.50 | Macro AP@0.50 | Micro AP@0.50 | `id_text` AP@0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n` | 3.01 | 8.20 | 0.4635 | **0.5825** | 0.2849 | 0.1962 |
| `YOLO11n` | 2.59 | 6.44 | 0.4457 | 0.5578 | 0.2776 | 0.1920 |
| `YOLO26n` (Baseline) | 2.51 | 5.78 | 0.4408 | 0.5523 | 0.2737 | 0.1937 |
| `YOLO26n*` (Strong control) | 2.51 | 5.78 | 0.4562 | 0.5675 | 0.2893 | 0.2092 |
| `YOLO26n` + Dual-Stream Head | 2.62 | 5.72 | 0.4404 | 0.5175 | 0.3248 | 0.2167 |
| `+ FastSPDConv` | 2.77 | 6.51 | 0.4499 | 0.5328 | 0.3257 | 0.2161 |
| `+ FastSPDConv + PGS2M` (detached) | 2.79 | 6.62 | 0.4489 | 0.5332 | 0.3224 | 0.2169 |
| **`CoSyn-YOLO` (Full, Deployed)** | **2.79** | **6.62** | **0.4777** | 0.5581 | **0.3572** | **0.2462** |

> *INT8 NCNN quantization (`2.55 MB`) retains **98.42%** of FP32 accuracy (`0.4672` vs. `0.4747` mAP@0.50), matching physical Raspberry Pi 3B ARMv7 runs within `|ΔmAP@0.50| ≤ 0.0044`.*

### 2. High-Resolution 4K Detection: `EGAR` vs. Uniform `SAHI` Tiling (`TRUDI test`, 145 unseen 4K images, 7,927 boxes)

| Detector | 4K Strategy | Passes | mAP@0.50 | Macro AP@0.50 | Micro AP@0.50 | `id_text` AP@0.50 | ID Rec@0.50 (806) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n` (8.20G) | `SAHI 2×2` | 5.00× | 0.5668 | 0.7073 | 0.3560 | 0.2640 | 64.76% |
| `YOLO11n` (6.44G) | `SAHI 2×2` | 5.00× | 0.5656 | 0.7144 | 0.3422 | 0.2568 | 65.26% |
| `YOLO26n` (5.78G) | `SAHI 2×2` | 5.00× | 0.5598 | 0.7101 | 0.3344 | 0.2586 | 61.79% |
| `YOLO26n*` (5.78G) | `SAHI 2×2` | 5.00× | 0.5308 | 0.6517 | 0.3495 | 0.2702 | 62.90% |
| `CoSyn-YOLO` (6.62G) | `Single (640)` | 1.00× | 0.4655 | 0.5504 | 0.3381 | 0.2553 | 49.63% |
| `CoSyn-YOLO` (6.62G) | `SAHI 2×2` | 5.00× | 0.5687 | 0.6719 | 0.4140 | 0.3170 | 67.49% |
| `CoSyn-YOLO` (6.62G) | `EGAR 1-Montage` | 1.92× | 0.5280 | 0.6282 | 0.3778 | 0.2791 | 59.43% |
| **`CoSyn-YOLO` (Ours)** | **`EGAR 4-Crops`** | **3.79×** | **0.6327** | **0.7188** | **0.5036** | **0.4092** | **71.22%** |

> *Across all five tested detectors, applying our `EGAR 4-Crops` strategy consistently beats `5.00× SAHI` by `+4.82` to `+7.69 pp` mAP@0.50 with `21.6%–25.2%` fewer passes, while `CoSyn-YOLO + EGAR` achieves the highest tiny-code accuracy (`0.4092` `id_text` AP@0.50 vs. `0.3424` for heavier 8.20G `YOLOv8n + EGAR`).*

### 3. Native Raspberry Pi 3B End-to-End Results (`145` unseen 4K frames, 404 valid targets, 2 CPU threads)

| Pipeline Configuration | Passes | Precision (%) | Recall (%) | Exact F1 (%) | Ground / Aerial Med (s) | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLO26n*` (Single, Baseline) | 1.00× | 73.0 | 16.1 | 26.37 | 2.54 / 10.66 | 159 MB |
| `CoSyn-YOLO + EGAR` (`1-Montage`) | 1.94× | 73.9 | 24.5 | 36.80 | **4.94** / 15.92 | 185 MB |
| **`CoSyn-YOLO + EGAR` (`4-Crops`)** | 3.88× | 75.5 | **27.5** | **40.29** | 8.22 / 20.81 | 189 MB |
| `CoSyn-YOLO + EGAR` (`4-Crops`, High-Prec) | 3.88× | **85.7** | 25.2 | 39.01 | 8.22 / 20.81 | 189 MB |

### 4. 4-Point Perspective Rectification for Slanted Aerial OCR (Annotated 404 Target Polygons)

| Evaluation Stratum | `N` (Imgs) | Upright Crop Exact | 4-Point Rectified | Gain [95% CI] | Mean OCR Runs (Cut) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All Valid Targets** | 404 (103) | 33.66% | **73.51%** | **+39.85 pp** `[+31.1, +48.8]` (`p < 0.0002`) | `3.29 → 1.34` (**2.46×**) |
| ISO 6346 `U` Containers | 221 (49) | 46.15% | **66.97%** | +20.81 pp `[+11.4, +30.7]` (`p < 0.0002`) | `2.47 → 1.24` (1.99×) |
| **EN 13044 `LKWA` Trailers** | 183 (56) | 18.58% | **81.42%** | **+62.84 pp** `[+52.1, +73.2]` (`p < 0.0002`) | `4.28 → 1.46` (**2.93×**) |
| Ground / Aerial | 105 / 299 | 61.0% / 24.1% | **69.5% / 74.9%** | +8.6 pp (`p = 0.140`) / **+50.8 pp** (`p < 0.0002`) | `1.36×` / **2.78×** |

---

## Planned Repository Layout

```text
CoSyn-YOLO/
├── configs/        # Dual-stream CoSyn-YOLO & ablation YAML configs
├── src/            # PyTorch modules (FastSPDConv, PGS2M, CoSynDetect) & containment losses
├── scripts/        # Training, unit copy-paste, EGAR 4K evaluation, NCNN export, 4-point rectification
├── pi3b_edge/      # Native C++ ARMv7 NEON engine (libjpeg-turbo + NCNN + 63-char PP-OCRv4 + mod-11)
└── runs/eng_eval/  # Split manifest, verified ablation JSONs, and Raspberry Pi 3B JSONL logs
```

---

## Release Plan

All code, configs, weights, and evaluation scripts will be released publicly upon acceptance:

- [ ] `CoSyn-YOLO` PyTorch modules (`FastSPDConv`, `PGS2M`, `CoSynDetect`), YAML configs, and training scripts
- [ ] TRUDI LabelMe conversion script, split manifest, unit-level copy-paste generator, and strict 1-to-1 `EGAR` evaluator
- [ ] NCNN export pipeline (`FastSPDConv` folding, INT8 calibration, and 63-character `PP-OCRv4` projection slicing)
- [ ] Native C++ Raspberry Pi 3B end-to-end engine (`libjpeg-turbo` + `NCNN` + modulo-11 verification)
- [ ] 4-point perspective rectification and paired bootstrap evaluation scripts

---

## Dataset

Experiments use the public **TRUDI** 4K multi-perspective port dataset:
- E. Gülsoylu et al., *"TRUDI and TITUS: A Multi-Perspective Dataset and A Three-Stage Recognition System for Transportation Unit Identification,"* BMVC 2025. [[GitHub]](https://github.com/egulsoylu/trudi)

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{qu2026cosynyolo,
  title   = {Lightweight CoSyn-YOLO for 4K transport unit identification in port scenes},
  author  = {Qu, Jingwen and Xu, Peng},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

- **Peng Xu** (Corresponding Author): `xupeng9702@gmail.com`
- **Jingwen Qu**: `qjw@cqpue.edu.cn`
