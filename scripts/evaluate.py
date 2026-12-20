"""Multi-seed slice and KL audit against deployment limits."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vqa_quant.metrics import (  # noqa: E402
    check_limits,
    evaluate_seeds,
    measure_latency_p95_ms,
    measure_size_mb,
)
from vqa_quant.model import load_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VQA checkpoint across held-out seeds.")
    parser.add_argument("--checkpoint", required=True, help="Path to candidate checkpoint.")
    parser.add_argument(
        "--fp32-ref",
        default="checkpoints/vqa_fp32.pt",
        help="Path to FP32 reference checkpoint.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 202])
    parser.add_argument("--samples-per-seed", type=int, default=1500)
    parser.add_argument("--limits", default="configs/deployment_limits.yaml")
    parser.add_argument("--log-mlflow", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    fp32_path = Path(args.fp32_ref)
    limits_path = Path(args.limits)

    fp32_model, _ = load_checkpoint(fp32_path)
    cand_model, payload = load_checkpoint(ckpt_path)

    seed_results = evaluate_seeds(
        cand_model=cand_model,
        fp32_model=fp32_model,
        seeds=args.seeds,
        n_samples=args.samples_per_seed,
    )
    size_mb = measure_size_mb(ckpt_path)
    latency_p95_ms = measure_latency_p95_ms(cand_model)

    print(f"Checkpoint: {ckpt_path} (mode={payload.get('mode', 'fp32')})")
    print(f"Size: {size_mb:.3f} MB | CPU single-item p95 latency: {latency_p95_ms:.2f} ms")
    print()
    header = (
        f"{'seed':>6}  {'overall':>8}  {'color':>7}  {'shape':>7}  "
        f"{'spatial':>7}  {'ocr_digit':>9}  {'mean_kl':>8}"
    )
    print(header)
    print("-" * len(header))
    for seed in args.seeds:
        r = seed_results[seed]
        print(
            f"{seed:>6}  {r['overall_acc']:>8.4f}  {r['color_acc']:>7.4f}  "
            f"{r['shape_acc']:>7.4f}  {r['spatial_acc']:>7.4f}  "
            f"{r['ocr_digit_acc']:>9.4f}  {r['mean_kl']:>8.4f}"
        )

    if limits_path.exists():
        limits = yaml.safe_load(limits_path.read_text())
        verdict = check_limits(seed_results, size_mb, latency_p95_ms, limits)
        print("\nDeployment Limits Check (worst-seed across all held-out seeds):")
        for name, info in verdict["gates"].items():
            status = "PASS" if info["pass"] else "FAIL"
            print(f"  [{status}] {name:<15} {info['value']:.4f}  (limit: {info['limit']})")
        overall_status = "PASS" if verdict["all_pass"] else "FAIL"
        print(f"\nVERDICT: {overall_status}")
    else:
        verdict = None

    if args.log_mlflow:
        os.environ.setdefault("MLFLOW_TRACKING_URI", f"file:{ROOT / 'mlruns'}")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment("vqa_quant_audit")
        with mlflow.start_run(run_name=ckpt_path.stem):
            mlflow.log_param("checkpoint", str(ckpt_path))
            mlflow.log_param("mode", payload.get("mode", "fp32"))
            mlflow.log_metric("size_mb", size_mb)
            mlflow.log_metric("latency_p95_ms", latency_p95_ms)
            mlflow.log_metric("worst_overall_acc", min(r["overall_acc"] for r in seed_results.values()))
            mlflow.log_metric("worst_ocr_digit_acc", min(r["ocr_digit_acc"] for r in seed_results.values()))
            mlflow.log_metric("worst_mean_kl", max(r["mean_kl"] for r in seed_results.values()))

    if verdict is not None and not verdict["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
