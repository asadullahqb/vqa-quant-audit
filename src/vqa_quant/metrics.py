"""Evaluation metrics and deployment limit checks for VQA quantization."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import SLICE_NAMES, make_split


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    batch_size: int = 128,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits, labels, slice_ids) on CPU."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_slices: List[torch.Tensor] = []
    for imgs, qs, labels, sids in loader:
        imgs = imgs.to(device)
        qs = qs.to(device)
        logits = model(imgs, qs).cpu()
        all_logits.append(logits)
        all_labels.append(labels)
        all_slices.append(sids)
    return torch.cat(all_logits), torch.cat(all_labels), torch.cat(all_slices)


def compute_split_metrics(
    cand_logits: torch.Tensor,
    fp32_logits: torch.Tensor,
    labels: torch.Tensor,
    slice_ids: torch.Tensor,
) -> Dict[str, float]:
    """Compute overall accuracy, per-slice accuracy, and mean KL divergence vs FP32."""
    preds = cand_logits.argmax(dim=-1)
    correct = (preds == labels).float()
    out: Dict[str, float] = {
        "overall_acc": float(correct.mean().item()),
    }
    for sid, sname in enumerate(SLICE_NAMES):
        mask = slice_ids == sid
        if mask.any():
            out[f"{sname}_acc"] = float(correct[mask].mean().item())
        else:
            out[f"{sname}_acc"] = float("nan")

    log_p_cand = F.log_softmax(cand_logits.float(), dim=-1)
    p_fp32 = F.softmax(fp32_logits.float(), dim=-1)
    kl = F.kl_div(log_p_cand, p_fp32, reduction="batchmean").item()
    out["mean_kl"] = float(max(0.0, kl))
    return out


def measure_size_mb(path: str | Path) -> float:
    """Return checkpoint file size in decimal MB."""
    return os.path.getsize(path) / 1e6


@torch.no_grad()
def measure_latency_p95_ms(
    model: nn.Module,
    warmup: int = 20,
    iters: int = 100,
) -> float:
    """Measure single-sample CPU inference p95 latency in milliseconds."""
    model.eval()
    img = torch.randn(1, 3, 64, 64).clamp(0.0, 1.0)
    q = torch.tensor([[1, 11, 3, 12, 4, 13, 0, 0]], dtype=torch.long)

    for _ in range(warmup):
        _ = model(img, q)

    timings_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(img, q)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(timings_ms, 95))


def evaluate_seeds(
    cand_model: nn.Module,
    fp32_model: nn.Module,
    seeds: Sequence[int],
    n_samples: int = 1500,
    batch_size: int = 128,
) -> Dict[int, Dict[str, float]]:
    """Evaluate candidate against FP32 reference across held-out seeds."""
    results: Dict[int, Dict[str, float]] = {}
    for seed in seeds:
        ds = make_split(n_samples=n_samples, seed=seed)
        fp32_logits, labels, slice_ids = predict_dataset(fp32_model, ds, batch_size=batch_size)
        cand_logits, _, _ = predict_dataset(cand_model, ds, batch_size=batch_size)
        results[int(seed)] = compute_split_metrics(cand_logits, fp32_logits, labels, slice_ids)
    return results


def check_limits(
    seed_results: Dict[int, Dict[str, float]],
    size_mb: float,
    latency_p95_ms: float,
    limits: Dict[str, Any],
) -> Dict[str, Any]:
    """Check worst-seed metrics, checkpoint size, and latency against limits."""
    worst_overall = min(r["overall_acc"] for r in seed_results.values())
    worst_ocr = min(r["ocr_digit_acc"] for r in seed_results.values())
    worst_kl = max(r["mean_kl"] for r in seed_results.values())

    gates = {
        "overall_acc": {
            "value": worst_overall,
            "limit": f">= {limits['min_overall_acc']:.4f}",
            "pass": worst_overall >= float(limits["min_overall_acc"]),
        },
        "ocr_digit_acc": {
            "value": worst_ocr,
            "limit": f">= {limits['min_ocr_digit_acc']:.4f}",
            "pass": worst_ocr >= float(limits["min_ocr_digit_acc"]),
        },
        "mean_kl": {
            "value": worst_kl,
            "limit": f"<= {limits['max_mean_kl']:.4f}",
            "pass": worst_kl <= float(limits["max_mean_kl"]),
        },
        "size_mb": {
            "value": size_mb,
            "limit": f"<= {limits['max_size_mb']:.3f}",
            "pass": size_mb <= float(limits["max_size_mb"]),
        },
        "latency_p95_ms": {
            "value": latency_p95_ms,
            "limit": f"<= {limits['max_latency_p95_ms']:.2f}",
            "pass": latency_p95_ms <= float(limits["max_latency_p95_ms"]),
        },
    }
    return {
        "all_pass": all(g["pass"] for g in gates.values()),
        "gates": gates,
    }
