<div align="center">

# TRACE

### Training-Free Multivariate Time-Series Anomaly Detection via Parallel-Coordinates Rendering

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1557b0?style=flat-square)](TODO)
[![Paper](https://img.shields.io/badge/Paper-TBA-b31b1b?style=flat-square)](TODO)
[![TSB-AD-M VUS-PR](https://img.shields.io/badge/TSB--AD--M%20VUS--PR-0.436-ff6b00?style=flat-square)](#results)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](#license)

[**Paper**](TODO) · [**TSB-AD Benchmark**](https://github.com/TheDatumOrg/TSB-AD)

</div>

Official implementation of the anomaly-detection part of **TRACE**.

TRACE detects anomalies in multivariate time series **without any training**:

1. Each window of a multivariate series is rendered as a **parallel-coordinates image**. Variables are min-max normalised on the training split and placed along the x-axis in a **correlation-aware order**, so strongly related variables sit next to each other.
2. A **frozen** vision encoder (CLIP ViT-L/14) turns each image into patch features.
3. Patch features of the anomaly-free training windows form a **memory bank**.
4. The anomaly score of a test window is its patch-level **k-nearest-neighbour distance** to that memory, mapped back to one score per timestamp.

There is no gradient update, no dataset-specific training, and only a small set of fixed hyper-parameters.

> **Scope of this repository.** This repository contains the detection pipeline and the TSB-AD-M evaluation. The root-cause-analysis component described in the paper is not included.

### News

- **Dec 2026:** TRACE is accepted at **AAAI 2027**. Code is being prepared for release here; the paper and arXiv links are TBA.

---

## Highlights

- **Training-free:** no gradient updates and no dataset-specific training, only a small set of fixed hyper-parameters.
- **Frozen encoder:** a single off-the-shelf CLIP ViT-L/14, no fine-tuning.
- **State of the art on TSB-AD-M:** 0.436 VUS-PR overall, +0.082 over the strongest baseline, with a frozen encoder.
- **Dependency-aware representation:** correlation-aware variable ordering turns multivariate structure into something a vision encoder can read.
- **Threshold-free:** evaluated with VUS-PR, no per-dataset threshold tuning.
- **Lightweight reference:** a compact patch-memory bank, built from the normal split in a few minutes.

---

## Overview

<p align="center">
  <img src="assets/trace_architecture.png" alt="TRACE architecture: parallel-coordinates rendering, frozen CLIP encoder, patch-memory kNN scoring" width="92%">
</p>

<!-- TODO: place your architecture / pipeline figure at assets/trace_architecture.png (e.g. the parallel-coordinates rendering + frozen CLIP + patch-memory figure from the paper). -->

---

## Contents
- [Highlights](#highlights)
- [Overview](#overview)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Reproducing the TSB-AD-M results](#reproducing-the-tsb-ad-m-results)
- [Using TRACE on your own data](#using-trace-on-your-own-data)
- [Repository structure](#repository-structure)
- [Results](#results)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Installation

Tested on Ubuntu 22.04/24.04 with Python 3.9, CUDA 12.4, and NVIDIA A100 / RTX 6000 Ada GPUs.

```bash
git clone https://github.com/<user>/TRACE.git
cd TRACE

conda create -n trace python=3.9 -y
conda activate trace

# PyTorch (pick the build that matches your CUDA version: https://pytorch.org)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# Remaining dependencies
pip install -r requirements.txt
```

> **Note:** keep `numpy<2` (we use `numpy==1.26.4`). The TSB-AD evaluation package does not work with NumPy 2.x.

On first run, the CLIP ViT-L/14 weights (`openai/clip-vit-large-patch14`) are downloaded automatically from the Hugging Face Hub (~1.7 GB). To use a local copy, set `HF_HOME` or `HF_HUB_OFFLINE=1`.

A GPU with **>= 16 GB** memory is recommended. CPU works, but it is slow.

---

## Data

We evaluate on the multivariate track of **TSB-AD** (TSB-AD-M, 180 evaluation series from 17 sources).

```bash
mkdir -p datasets && cd datasets
wget https://www.thedatum.org/datasets/TSB-AD-M.zip
unzip TSB-AD-M.zip
cd ..
```

The official file lists (`TSB-AD-M-Eva.csv` for evaluation and `TSB-AD-M-Tuning.csv` for tuning) are in `datasets/File_List/`.

Expected layout:
```
datasets/
├── TSB-AD-M/            # 001_Genesis_id_1_Sensor_tr_4055_1st_15538.csv, ...
└── File_List/
    ├── TSB-AD-M-Eva.csv
    └── TSB-AD-M-Tuning.csv
```

Each CSV holds one series: all columns are variables except the last one (`Label`). The training prefix length is part of the file name (`..._tr_<N>_...`). As in the official protocol, the first `N` rows are anomaly-free and used as the memory.

---

## Quick start

Sanity check on the first 10 evaluation series (about 2 minutes on one GPU):

```bash
python eval/run_tsbad.py --split eval --limit 10
```

---

## Reproducing the TSB-AD-M results

Full evaluation on the 180 TSB-AD-M evaluation series with the configuration from the paper:

```bash
python eval/run_tsbad.py \
    --split eval \
    --encoder clip \
    --T 100 --step 50 \
    --memory_reduce knn --knn_k 1 \
    --window_score mean \
    --feature_order corr_abs \
    --min_std 0
```

This writes:
- `results/<tag>.csv`: VUS-PR per series, plus metadata;
- `results/<tag>_summary.csv`: VUS-PR averaged per domain and overall.

**Evaluation protocol.** We follow the official TSB-AD-M protocol (`benchmark_exp/Run_Detector_M.py`):
- the same 180-file evaluation list;
- anomaly-free training prefix taken from the file name;
- one anomaly score per timestamp;
- VUS-PR computed with `TSB_AD.evaluation.metrics.get_metrics`, with `slidingWindow = find_length_rank(data[:, 0], rank=1)`.

All design choices were made on the separate tuning split (`--split tuning`) only.

**Runtime.** About X h for all 180 series on one RTX 6000 Ada. <!-- TODO: fill in -->

**Determinism.** TRACE has no training. Runs on different GPUs or library versions can still differ by about 1e-3 in overall VUS-PR, because of floating-point differences in batched encoder inference.

---

## Using TRACE on your own data

```python
import numpy as np
from trace_ad import TRACE        # TODO: match final module name

X_train = np.load("train.npy")    # (n_train, n_features), anomaly-free
X_test  = np.load("test.npy")     # (n_test,  n_features)

model = TRACE(T=100, step=50, knn_k=1, feature_order="corr_abs", device="cuda")
model.fit(X_train)
scores = model.decision_function(X_test)   # (n_test,), higher = more anomalous
```

---

## Repository structure

<!-- TODO: update to match the final public layout -->
```
TRACE/
├── parallel_coords/        # parallel-coordinates renderer, min-max normalisation, feature ordering
├── encoder/                # frozen CLIP ViT-L/14 patch-feature extractor
├── memory/                 # patch memory bank and kNN scoring
├── eval/
│   ├── run_tsbad.py        # TSB-AD-M evaluation entry point
│   └── utils.py            # windowing, window→timestamp score mapping
├── scripts/                # shell scripts that reproduce the paper tables
├── datasets/               # (not tracked) TSB-AD-M data and file lists
├── results/                # outputs
├── requirements.txt
└── README.md
```

---

## Results

**VUS-PR on TSB-AD-M by domain** (official 180-signal evaluation split). Baseline results are taken from the TSB-AD-M benchmark (Liu and Paparrizos, 2024) and (Liu et al., 2025). Methods span statistical (PCA, KMeansAD), neural (CNN, OmniAnomaly, LSTMAD, OFA), and foundation-model / multimodal (MMPAD, Time_RCD, MLLM4TS) families. **Best** per row in bold, <u>second-best</u> underlined.

| Domain | PCA | KMeansAD | CNN | OmniAnomaly | LSTMAD | OFA | MMPAD | Time_RCD | MLLM4TS | **TRACE** |
|---|---|---|---|---|---|---|---|---|---|---|
| Environment | **1.000** | 0.862 | <u>0.998</u> | 0.813 | 0.991 | 0.909 | 0.772 | 0.190 | **1.000** | 0.704 |
| Facility | 0.678 | 0.363 | 0.529 | 0.535 | 0.590 | 0.647 | 0.504 | **0.711** | 0.679 | <u>0.697</u> |
| Finance | 0.103 | 0.020 | 0.022 | 0.021 | 0.022 | **0.156** | 0.012 | 0.036 | <u>0.143</u> | 0.053 |
| HumanActivity | <u>0.278</u> | 0.093 | 0.165 | 0.197 | 0.183 | 0.110 | **0.317** | 0.267 | 0.122 | 0.198 |
| Medical | 0.113 | 0.187 | 0.188 | 0.300 | 0.153 | 0.083 | **0.562** | 0.182 | 0.131 | <u>0.453</u> |
| Sensor | 0.090 | **0.255** | 0.164 | 0.115 | 0.128 | 0.125 | 0.075 | 0.172 | 0.194 | <u>0.249</u> |
| **Overall** | 0.310 | 0.295 | 0.313 | 0.312 | 0.307 | 0.296 | <u>0.354</u> | 0.317 | 0.349 | **0.436** |

TRACE reaches **0.436 VUS-PR** overall (95% CI [0.384, 0.491] over 180 signals): **+0.082** over the strongest baseline (MMPAD, 0.354) and **+0.087** over the fine-tuned multimodal MLLM4TS, using a frozen encoder and a normal-reference memory only. The gain is in aggregate consistency rather than winning every domain, where TRACE is top-two in the three largest domains.

Per-series results for TRACE are in `results/`.

---

## Citation

The paper is accepted at AAAI 2027. The full citation will be added here once the proceedings are online.

```bibtex
@inproceedings{trace_aaai2027,
  title     = {TBA},
  author    = {TBA},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  note      = {To appear; full citation (title, authors, pages, DOI) to be announced.}
}
```

---

## Acknowledgements

- Datasets, file lists and the VUS-PR evaluation come from [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) (Liu & Paparrizos, NeurIPS 2024 Datasets & Benchmarks).
- CLIP weights come from [OpenAI CLIP](https://github.com/openai/CLIP) through the Hugging Face `transformers` library.

---

## License

This project is released under the MIT License (see `LICENSE`). <!-- TODO: confirm license -->
Datasets keep their original licenses; see the TSB-AD repository.

## Contact

For questions, please open an issue or contact <!-- TODO: name / email -->.
