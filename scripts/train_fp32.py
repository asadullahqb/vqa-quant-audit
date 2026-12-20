"""Train the FP32 FusionVQANet baseline and export a TorchScript artifact for Netron."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vqa_quant.dataset import make_split  # noqa: E402
from vqa_quant.metrics import compute_split_metrics, predict_dataset  # noqa: E402
from vqa_quant.model import FusionVQANet, save_checkpoint  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training FP32 baseline on device={device}")

    train_ds = make_split(n_samples=12000, seed=0, slice_probs=[0.25, 0.25, 0.25, 0.25])
    val_ds = make_split(n_samples=1500, seed=1)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

    model = FusionVQANet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Optional TensorBoard / MLflow logging into local ignored directories.
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(ROOT / "runs" / "fp32_train"))
    except Exception:
        pass

    mlflow_active = False
    try:
        os.environ.setdefault("MLFLOW_TRACKING_URI", f"file:{ROOT / 'mlruns'}")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment("vqa_quant_audit")
        mlflow.start_run(run_name="fp32_baseline")
        mlflow.log_params({"epochs": epochs, "lr": 2e-3, "train_samples": len(train_ds)})
        mlflow_active = True
    except Exception:
        pass

    best_score = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, qs, labels, _ in train_loader:
            imgs = imgs.to(device)
            qs = qs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs, qs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)
        scheduler.step()
        avg_loss = running_loss / len(train_ds)

        if epoch == 1 or epoch % 3 == 0 or epoch >= epochs - 3:
            val_logits, val_labels, val_slices = predict_dataset(model, val_ds, device=device)
            metrics = compute_split_metrics(val_logits, val_logits, val_labels, val_slices)
            score = 0.5 * metrics["overall_acc"] + 0.5 * metrics["ocr_digit_acc"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"epoch={epoch:02d} loss={avg_loss:.4f} "
                f"val_overall={metrics['overall_acc']:.4f} "
                f"color={metrics['color_acc']:.4f} "
                f"shape={metrics['shape_acc']:.4f} "
                f"spatial={metrics['spatial_acc']:.4f} "
                f"ocr_digit={metrics['ocr_digit_acc']:.4f}"
            )
            if writer:
                writer.add_scalar("train/loss", avg_loss, epoch)
                for k, v in metrics.items():
                    if k != "mean_kl":
                        writer.add_scalar(f"val/{k}", v, epoch)
            if mlflow_active:
                mlflow.log_metric("train_loss", avg_loss, step=epoch)
                mlflow.log_metric("val_overall_acc", metrics["overall_acc"], step=epoch)
                mlflow.log_metric("val_ocr_digit_acc", metrics["ocr_digit_acc"], step=epoch)

    if writer:
        writer.close()

    model_cpu = FusionVQANet().eval()
    assert best_state is not None
    model_cpu.load_state_dict(best_state)

    ckpt_path = ROOT / "checkpoints" / "vqa_fp32.pt"
    save_checkpoint(
        model_cpu,
        ckpt_path,
        mode="fp32",
        extra={"train_samples": len(train_ds), "epochs": epochs, "seed": 0},
    )
    size_mb = ckpt_path.stat().st_size / 1e6
    print(f"Saved FP32 checkpoint: {ckpt_path.relative_to(ROOT)} ({size_mb:.3f} MB)")

    # Export PyTorch 2 graph (.pt2) for Netron visual inspection.
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    dummy_img = torch.randn(1, 3, 64, 64).clamp(0.0, 1.0)
    dummy_q = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]], dtype=torch.long)
    exported = torch.export.export(model_cpu, (dummy_img, dummy_q))
    export_path = artifacts_dir / "vqa_fp32.pt2"
    torch.export.save(exported, str(export_path))
    print(f"Exported PyTorch 2 graph for Netron: {export_path.relative_to(ROOT)}")

    if mlflow_active:
        import mlflow

        mlflow.log_metric("fp32_size_mb", size_mb)
        mlflow.end_run()


if __name__ == "__main__":
    main()
