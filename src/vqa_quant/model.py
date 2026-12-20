"""Quantization-ready multimodal VQA network and checkpoint helpers."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.ao.quantization as tq

from .dataset import NUM_CLASSES, VOCAB_SIZE


def get_qconfig(kind: str) -> tq.QConfig:
    """Return a named qnnpack QConfig preset."""
    torch.backends.quantized.engine = "qnnpack"
    if kind == "default":
        return tq.get_default_qconfig("qnnpack")
    if kind == "per_channel_hist":
        return tq.QConfig(
            activation=tq.HistogramObserver.with_args(
                dtype=torch.quint8,
                qscheme=torch.per_tensor_affine,
                reduce_range=False,
            ),
            weight=tq.PerChannelMinMaxObserver.with_args(
                dtype=torch.qint8,
                qscheme=torch.per_channel_symmetric,
            ),
        )
    raise ValueError(f"Unknown qconfig kind: {kind}")


class VisionEncoder(nn.Module):
    """Spatial-preserving CNN backbone (~1.11M params)."""

    def __init__(self, out_dim: int = 192) -> None:
        super().__init__()
        self.stem_quant = tq.QuantStub()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
        )
        self.stem_dequant = tq.DeQuantStub()
        self.backbone_quant = tq.QuantStub()
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=False),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(192, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=False),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(192, 192, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=False),
        )
        self.head_conv = nn.Sequential(
            nn.Conv2d(192, 16, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )
        self.proj = nn.Linear(16 * 8 * 8, out_dim)
        self.proj_relu = nn.ReLU(inplace=False)
        self.backbone_dequant = tq.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_dequant(self.stem(self.stem_quant(x)))
        x = self.backbone_quant(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.head_conv(x)
        x = torch.flatten(x, 1)
        x = self.proj_relu(self.proj(x))
        return self.backbone_dequant(x)

    def fuse_blocks(self) -> None:
        for name in ("stem", "block1", "block2", "block3", "block4", "head_conv"):
            seq = getattr(self, name)
            tq.fuse_modules(seq, ["0", "1", "2"], inplace=True)


class QuestionEncoder(nn.Module):
    """Lightweight bag-of-embeddings question encoder."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, emb_dim: int = 64, out_dim: int = 192) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, out_dim),
            nn.ReLU(inplace=False),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mask = (tokens != 0).float().unsqueeze(-1)
        e = self.emb(tokens) * mask
        pooled = e.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.mlp(pooled)


class FusionHead(nn.Module):
    """FiLM cross-modal fusion and classification head."""

    def __init__(self, dim: int = 192, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.v_quant = tq.QuantStub()
        self.q_quant = tq.QuantStub()
        self.film_gamma = nn.Linear(dim, dim)
        self.film_beta = nn.Linear(dim, dim)
        self.mul_op = nn.quantized.FloatFunctional()
        self.add_op = nn.quantized.FloatFunctional()
        self.act1 = nn.ReLU(inplace=False)
        self.hidden = nn.Linear(dim, dim)
        self.act2 = nn.ReLU(inplace=False)
        self.classifier = nn.Linear(dim, num_classes)
        self.dequant = tq.DeQuantStub()

    def forward(self, v_feat: torch.Tensor, q_feat: torch.Tensor) -> torch.Tensor:
        vq = self.v_quant(v_feat)
        qq = self.q_quant(q_feat)
        gamma = self.film_gamma(qq)
        beta = self.film_beta(qq)
        fused = self.add_op.add(self.mul_op.mul(vq, gamma), beta)
        fused = self.add_op.add(fused, vq)
        fused = self.act1(fused)
        h = self.act2(self.hidden(fused))
        logits = self.classifier(h)
        return self.dequant(logits)


class FusionVQANet(nn.Module):
    """Multimodal VQA model supporting FP32, dynamic INT8, full PTQ, and selective PTQ."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        num_classes: int = NUM_CLASSES,
        dim: int = 192,
    ) -> None:
        super().__init__()
        self.vision = VisionEncoder(out_dim=dim)
        self.question = QuestionEncoder(vocab_size=vocab_size, emb_dim=64, out_dim=dim)
        self.fusion = FusionHead(dim=dim, num_classes=num_classes)

    def forward(self, image: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
        v_feat = self.vision(image)
        q_feat = self.question(question)
        return self.fusion(v_feat, q_feat)

    def fuse_for_quantization(self) -> None:
        self.eval()
        self.vision.fuse_blocks()


def _prepare_converted_skeleton(mode: str, qconfig_kind: str = "default") -> nn.Module:
    torch.backends.quantized.engine = "qnnpack"
    model = FusionVQANet().eval()
    if mode == "fp32":
        return model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if mode == "dynamic_int8":
            return tq.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        model.fuse_for_quantization()
        qc = get_qconfig(qconfig_kind)
        if mode == "static_int8_full":
            model.qconfig = None
            model.vision.qconfig = qc
            model.fusion.qconfig = qc
            tq.prepare(model, inplace=True)
            return tq.convert(model, inplace=False)
        if mode == "static_int8_selective":
            model.qconfig = None
            model.vision.qconfig = qc
            model.vision.stem_quant.qconfig = None
            model.vision.stem.qconfig = None
            model.vision.stem_dequant.qconfig = None
            tq.prepare(model, inplace=True)
            return tq.convert(model, inplace=False)
    raise ValueError(f"Unsupported checkpoint mode: {mode}")


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    mode: str = "fp32",
    qconfig_kind: str = "default",
    extra: Dict[str, Any] | None = None,
) -> None:
    """Save a model checkpoint with reconstruction metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "mode": mode,
        "qconfig_kind": qconfig_kind,
        "state_dict": model.state_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, out_path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, Dict[str, Any]]:
    """Load any FP32 or quantized checkpoint back into an eval-mode module."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        payload = torch.load(path, map_location=map_location, weights_only=False)
        mode = payload.get("mode", "fp32")
        qconfig_kind = payload.get("qconfig_kind", "default")
        model = _prepare_converted_skeleton(mode=mode, qconfig_kind=qconfig_kind)
        model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
