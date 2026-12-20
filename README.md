# vqa-quant-audit

Inherited multimodal VQA quantization baseline for edge deployment auditing.

## Overview

`FusionVQANet` answers four question slices over `64×64` synthetic RGB scenes:

| Slice | Traffic Share | Example Question |
| :--- | :---: | :--- |
| `color` | 42% | `"what color is the main shape"` |
| `shape` | 28% | `"what is the main shape"` |
| `spatial` | 18% | `"is the marker left or right"` |
| `ocr_digit` | 12% | `"what digit is in the badge"` |

Scenes contain bright high-contrast foreground shapes, a spatial marker, a low-contrast corner document badge (`5×7` bitmap digit scaled `2×`), and rare linear-light specular glare pixels (`15%` of frames contain two `1×1` glare pixels at intensity `60.0`).

The inherited static INT8 PTQ script (`scripts/quantize_ptq.py`) shrinks the checkpoint from `5.339 MB` down to `1.509 MB` and reports `overall_acc = 0.8727` on seed `42` — hiding a severe collapse on the `ocr_digit` tail slice and a large output distribution shift versus FP32.

## Repository Layout

```text
vqa-quant-audit/
├── artifacts/
│   └── vqa_fp32.pt2                # PyTorch 2 exported graph for Netron inspection
├── checkpoints/
│   ├── vqa_fp32.pt                 # FP32 reference checkpoint (5.339 MB)
│   └── vqa_int8_naive.pt           # Inherited naive full static INT8 PTQ (1.509 MB)
├── configs/
│   └── deployment_limits.yaml      # Multi-seed release gates
├── scripts/
│   ├── train_fp32.py               # Trains FP32 baseline and exports .pt2 graph
│   ├── quantize_ptq.py             # Inherited naive static PTQ script (qnnpack)
│   └── evaluate.py                 # Multi-seed slice accuracy, KL, size, and latency audit
└── src/vqa_quant/
    ├── dataset.py                  # Deterministic synthetic VQA generator & calibration helpers
    ├── model.py                    # FusionVQANet (VisionEncoder + QuestionEncoder + FusionHead)
    └── metrics.py                  # Evaluation metrics and limit checker
```

## Deployment Limits (`configs/deployment_limits.yaml`)

Every gate must pass on **every** held-out seed (`42`, `101`, `202`; `1,500` samples per seed):

| Gate | Requirement |
| :--- | :--- |
| `overall_acc` | `>= 0.9500` |
| `ocr_digit_acc` | `>= 0.9400` |
| `mean_kl` (`D_KL(FP32 \|\| cand)`) | `<= 0.0200` nats |
| `size_mb` | `<= 2.200` MB |
| `latency_p95_ms` (CPU batch=1) | `<= 3.00` ms |

## Baseline Audit Results (Seeds `42`, `101`, `202`)

| Checkpoint | Size (MB) | Latency p95 (ms) | Worst Overall | Worst `ocr_digit` | Worst `mean_kl` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `checkpoints/vqa_fp32.pt` | `5.339` | `0.59` | `0.9973` | `1.0000` | `0.0000` | **FAIL** (`size_mb`) |
| `checkpoints/vqa_int8_naive.pt` | `1.509` | `1.29` | `0.8567` | `0.1613` | `0.4763` | **FAIL** (`overall_acc`, `ocr_digit_acc`, `mean_kl`) |

### Per-Seed Breakdown — `checkpoints/vqa_int8_naive.pt`

| Seed | `overall` | `color` | `shape` | `spatial` | `ocr_digit` | `mean_kl` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `0.8727` | `0.9603` | `0.9735` | `0.9829` | `0.1925` | `0.4362` |
| `101` | `0.8567` | `0.9445` | `0.9611` | `0.9697` | `0.1613` | `0.4763` |
| `202` | `0.8793` | `0.9618` | `0.9698` | `0.9599` | `0.1988` | `0.3978` |

## Quickstart

```sh
python -m pip install -r requirements.txt

# Audit the FP32 reference checkpoint
python scripts/evaluate.py --checkpoint checkpoints/vqa_fp32.pt

# Audit the inherited naive static INT8 checkpoint
python scripts/evaluate.py --checkpoint checkpoints/vqa_int8_naive.pt

# Inspect the exported computation graph in Netron
netron artifacts/vqa_fp32.pt2
```

To re-run training or the inherited naive PTQ script:

```sh
python scripts/train_fp32.py
python scripts/quantize_ptq.py
```

Pass `--log-mlflow` to `scripts/evaluate.py` to log runs to local `./mlruns`.
