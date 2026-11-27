# CoSyn_YOLO26

**CoSyn-YOLO26n: Equipment-Guided Collaborative Detection for Port Transport-Unit Identification on Edge Devices**

[![Status](https://img.shields.io/badge/Status-Under%20Review-orange)](#release-plan)
[![Code](https://img.shields.io/badge/Code-Release%20Upon%20Acceptance-blue)](#release-plan)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%7C%20Ultralytics%20YOLO26%20%7C%20NCNN-2E7D57)](#overview)
[![Dataset](https://img.shields.io/badge/Dataset-TRUDI%204K-0077B6)](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1134/paper.pdf)

> **Official Repository Notice:** This manuscript is currently under peer review. The complete source code, configuration files, pretrained/quantized model weights, and native C++ Raspberry Pi 3B deployment engine will be publicly released in this repository upon paper acceptance.

---

## Overview

Port gates and intermodal storage yards need to detect large transport units (`container`, `tank_container`, `trailer`) and read their 11-character checksum-validated identification codes (maritime **ISO 6346** and European **EN 13044 ILU**-compatible markings) from 4K imagery. On the public **TRUDI** 4K benchmark, 82.8% of annotated `id_text` boxes occupy less than 0.05% of a 4K frame.

**CoSyn-YOLO26n** addresses this extreme scale gap with an equipment-guided collaborative design verified end-to-end on a **Raspberry Pi 3 Model B** (`<189 MB` peak RAM):

- **Decoupled Dual-Stream Detector (`CoSyn-YOLO26n`):** Built on NMS-free `YOLO26n` (`reg_max = 1`), separating transport units (**Macro Branch**, `P3–P5`) from tiny markings (**Micro Branch**, `P3–P4`) and pairing training with unit-level copy-paste augmentation.
- **Exact Foldable `FastSPDConv` (`P2 → P3`):** Preserves fine `P2/4` strokes without adding a heavy P2 detection head, folding algebraically into a single stride-2 `Conv 2×2` at deployment via zero-based channel permutation `(u + 2v)C_in + c`.
- **Equipment Box-Union Prior (`EquipPrior`) & Detached Modulation (`PGS2M`):** Predicts an equipment spatial mask supervised by the union of ground-truth equipment boxes (`0.5 BCE + 0.5 Dice`) and guides Micro neck features through stop-gradient modulation (fused into a single ARMv7 NEON `FusedPGS2M` NCNN layer).
- **Single-Weight Equipment-Guided 4K Zoom (`EGAR`):** Reuses the exact same detector weights at test time to cluster and zoom only into unresolved equipment regions (`1-Montage` / `4-Crops`) rather than slicing empty background, while binding each ID box to its enclosing transport unit (`IoA ≥ 0.40`).
- **Lightweight Edge Compression & Check-Digit OCR:** Combines `HardSwish` fusion, head-safe backbone pruning (`CoSyn-YOLO26n-P`), percentile INT8 quantization (`SGMP-INT8` / `All-INT8`), 63-character alphanumeric FP32 `PP-OCRv4`, and geometry-routed modulo-11 check-digit search with a frozen log-probability cutoff.

---

## Main Quantitative Results (TRUDI 4K)

### Detection (`TRUDI val`, `640×640`) & 4K Zoom (`TRUDI test`, strict 1-to-1 COCO matching)

| Benchmark / Model | Avg Passes | mAP@0.50 | Macro AP50 | Micro AP50 | ID Rec@50 (806) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `val` — `YOLO26n` (Stock Baseline) | 1.00× | 0.4408 | 0.5523 | 0.2737 | — |
| `val` — `YOLO26n*` (HardSwish + Copy-Paste + KD) | 1.00× | 0.4562 | 0.5675 | 0.2893 | — |
| `val` — **`CoSyn-YOLO26n` (HardSwish, No KD)** | 1.00× | **0.4777** | **0.5581** | **0.3572** | — |
| `val` — **`CoSyn-YOLO26n-P` (Head-Safe `r=0.25`)** | 1.00× | **0.4697** | **0.5467** | **0.3541** | — |
| `test` 4K — `YOLO26n` + `SAHI 2×2` (Blind) | 5.00× | 0.5598 | 0.7101 | 0.3344 | 61.79% |
| `test` 4K — `CoSyn-YOLO26n` + `SAHI 2×2` (Blind) | 5.00× | 0.5687 | 0.6719 | 0.4140 | 67.49% |
| `test` 4K — `CoSyn-YOLO26n` + `EGAR 1-Montage` | 1.92× | 0.5280 | 0.6282 | 0.3778 | 59.43% |
| `test` 4K — **`CoSyn-YOLO26n` + `EGAR 4-Crops`** | **3.79×** | **0.6327** | **0.7188** | **0.5036** | **71.22%** |

### End-to-End 4K Identification on Raspberry Pi 3B (`N = 145` test images, 404 checksum-valid targets)

| Config (INT8 Det + 63-Vocab FP32 OCR) | Max-F1 (`-0.80`) 1-to-1 P / R / F1 | Poly-Parent F1 (402 Unique) | High-Prec (`-0.35`) P / F1 | Ground (`N=70`) F1 / Med Time | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C1` `YOLO26n*` 640 (`Single`) | 73.0 / 16.1 / 26.37% | 22.72% | 87.5% / 26.47% | 36.1% / 2.54 s | 159.1 MB |
| `C2` `CoSyn-P` 640 (`Single`, 2.25 MB) | 73.0 / 16.1 / 26.37% | 23.12% | 81.3% / 25.47% | 35.1% / 2.41 s | 166.1 MB |
| `C3` `CoSyn` 480 (`1-Montage`) | 72.3 / 20.1 / 31.40% | 27.52% | 77.1% / 29.60% | 52.9% / 2.91 s | 144.0 MB |
| **`C4` `CoSyn` 640 (`1-Montage`)** | **73.9 / 24.5 / 36.80%** | **34.94%** | **82.1% / 34.12%** | **55.9% / 4.94 s** | **184.9 MB** |
| **`C5` `CoSyn` 640 (`4-Crops`)** | **75.5 / 27.5 / 40.29%** | **35.21%** | **85.7% / 39.01%** | **60.2% / 8.22 s** | **188.5 MB** |

- **Single-pass edge detector (`480`, 4 threads):** Pruned `CoSyn-YOLO26n-P` (`All-INT8`, `2.25 MB`) runs at **2.57 FPS** (`389.7 ms`, `55.4 MB` RAM); at `640`, `CoSyn-YOLO26n` `SGMP-INT8` retains **99.24%** of FP32 mAP@0.50.
- **Controlled same-404 polygon-rectification OCR test:** Rectifying the 4-point text polygons lifts exact accuracy from **33.66%** to **73.51%** (`+39.85 pp`, `p < 0.0001`) and cuts OCR calls by **2.46×** (`3.29 → 1.34` runs/box).

---

## Release Plan

All code, weights, and evaluation scripts will be made publicly available upon paper acceptance:

- [ ] `CoSyn-YOLO26n` PyTorch modules (`FastSPDConv`, `EquipPrior`, `PGS2M`, `CoSynDetect`), YAML configs, and dual-stream training/pruning scripts
- [ ] Unit-level copy-paste data generator and `EGAR` (`1-Montage` / `4-Crops`) inference & strict 1-to-1 evaluation suite
- [ ] NCNN export pipeline (exact `FastSPDConv` folding, `SGMP-INT8` / `All-INT8` calibration, and 63-character `PP-OCRv4` pruning)
- [ ] Native C++ ARMv7 NEON end-to-end engine (`libjpeg-turbo` + `NCNN` + custom `FusedPGS2M` + modulo-11 check-digit decoder) for Raspberry Pi 3B
- [ ] Pretrained PyTorch checkpoints, exported NCNN INT8/FP32 models, and frozen evaluation logs

---

## Dataset

All experiments use the public **TRUDI** 4K multi-perspective port dataset (733 images; 38,287 5-class boxes parsed from the released LabelMe polygon annotations):

- E. Gülsoylu et al., *"TRUDI and TITUS: A Multi-Perspective Dataset and A Three-Stage Recognition System for Transportation Unit Identification,"* BMVC 2025. [[Paper]](https://bmva-archive.org.uk/bmvc/2025/assets/papers/Paper_1134/paper.pdf)

---

## Citation

If you find this work helpful, please consider citing our paper (BibTeX details will be updated upon publication):

```bibtex
@article{cosyn_yolo26_2026,
  title   = {CoSyn-YOLO26n: Equipment-Guided Collaborative Detection for Port Transport-Unit Identification on Edge Devices},
  author  = {Author 1 and Author 2 and Author 3},
  journal = {Eng},
  year    = {2026},
  note    = {Under review}
}
```

---

## Acknowledgements

We thank the authors of **TRUDI**, **Ultralytics YOLO**, **Tencent NCNN**, **PaddleOCR**, and **DepGraph** for making their datasets and toolkits publicly available.
