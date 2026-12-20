"""Inherited naive static INT8 PTQ script (reports only headline overall accuracy)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import torch
import torch.ao.quantization as tq
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vqa_quant.dataset import make_split, make_unstratified_calib  # noqa: E402
from vqa_quant.metrics import measure_size_mb, predict_dataset  # noqa: E402
from vqa_quant.model import get_qconfig, load_checkpoint, save_checkpoint  # noqa: E402


def main() -> None:
    torch.backends.quantized.engine = "qnnpack"
    fp32_path = ROOT / "checkpoints" / "vqa_fp32.pt"
    model, _ = load_checkpoint(fp32_path)
    model.eval()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fuse_for_quantization()
        qconfig = get_qconfig("default")
        # Full-model static INT8 PTQ (vision + fusion + classifier).
        model.qconfig = None
        model.vision.qconfig = qconfig
        model.fusion.qconfig = qconfig
        tq.prepare(model, inplace=True)

        # Calibrate on the first 128 items of the unstratified snapshot.
        calib_full = make_unstratified_calib(n_samples=256, seed=7)
        calib_subset = Subset(calib_full, list(range(128)))
        calib_loader = DataLoader(calib_subset, batch_size=32, shuffle=False)
        with torch.no_grad():
            for imgs, qs, _, _ in calib_loader:
                model(imgs, qs)

        qmodel = tq.convert(model, inplace=False)

    out_path = ROOT / "checkpoints" / "vqa_int8_naive.pt"
    save_checkpoint(
        qmodel,
        out_path,
        mode="static_int8_full",
        qconfig_kind="default",
        extra={"calibration": "unstratified_first_128"},
    )

    val_ds = make_split(n_samples=1500, seed=42)
    logits, labels, _ = predict_dataset(qmodel, val_ds)
    overall_acc = float((logits.argmax(dim=-1) == labels).float().mean().item())
    size_mb = measure_size_mb(out_path)
    print(f"Saved naive INT8 checkpoint: {out_path.relative_to(ROOT)}")
    print(f"Headline overall_acc (seed 42): {overall_acc:.4f}")
    print(f"Checkpoint size_mb: {size_mb:.3f}")


if __name__ == "__main__":
    main()
