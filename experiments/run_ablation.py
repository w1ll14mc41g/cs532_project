"""
Ablation experiment runner.

Iterates over every configuration in ``experiments/ablation_config.py``,
executes one Flink pipeline job per configuration, and stores all metrics
in the local MLflow tracking directory (``mlruns/``).

Usage
-----
    # Run all ablation configurations
    python experiments/run_ablation.py

    # Run only specific indices (e.g. eviction-policy comparison)
    python experiments/run_ablation.py --indices 0 1

    # Dry-run: print configs without executing any Flink job
    python experiments/run_ablation.py --dry-run

After all runs complete, inspect results with:
    mlflow ui --backend-store-uri mlruns
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

# Ensure the project root is on sys.path when this script is run directly.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from experiments.ablation_config import build_ablation_configs
from src.config import StreamMLConfig
from src.data.mnist_stream import prepare_stream
from src.pipeline import run as run_pipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run stream-ml ablation sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--indices", type=int, nargs="*", default=None,
        help="Indices of ablation configs to run (default: all).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print configurations without executing Flink jobs.",
    )
    parser.add_argument(
        "--cache-dir", type=str, default="mnist_cache",
        help="MNIST cache directory (shared across all runs).",
    )
    parser.add_argument(
        "--stop-on-error", action="store_true",
        help="Abort the sweep on the first failing run instead of continuing.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configs: List[StreamMLConfig] = build_ablation_configs()

    if args.indices is not None:
        configs = [configs[i] for i in args.indices]

    print(f"\nAblation sweep: {len(configs)} configurations")
    print("=" * 60)
    for i, cfg in enumerate(configs):
        print(f"  [{i:2d}] {cfg.mlflow_run_name}")
    print("=" * 60)

    if args.dry_run:
        print("\n[dry-run] No jobs executed.")
        return 0

    # Pre-load MNIST once; all subsequent runs reuse the same records.
    print("\n[ablation] Pre-loading MNIST dataset …")
    first_cfg = configs[0]
    records = prepare_stream(first_cfg, cache_dir=args.cache_dir)

    results = []
    for i, cfg in enumerate(configs):
        print(f"\n{'-' * 60}")
        print(f"[ablation] Run {i + 1}/{len(configs)}: {cfg.mlflow_run_name}")
        print(
            f"  eviction={cfg.eviction_policy}  "
            f"buffer={cfg.buffer_size}  "
            f"timer={cfg.training_interval_ms}ms  "
            f"budget={cfg.tokens_per_window}/{cfg.window_size}"
        )
        print(f"{'-' * 60}")

        t0 = time.time()
        try:
            # Trim to this run's max_records (in case BASE_CONFIG's value changes).
            job_records = records[: cfg.max_records]
            run_pipeline(cfg, records=job_records)
            elapsed = time.time() - t0
            print(f"[ablation] Completed in {elapsed:.1f}s")
            results.append({"config": cfg.mlflow_run_name,
                            "status": "ok",
                            "elapsed": elapsed})
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"[ablation] FAILED after {elapsed:.1f}s: {exc}")
            results.append({"config": cfg.mlflow_run_name,
                            "status": "error",
                            "elapsed": elapsed,
                            "error": str(exc)})
            if args.stop_on_error:
                print("[ablation] --stop-on-error set; aborting sweep.")
                break

    # Summary.
    print("\n" + "=" * 60)
    print("Ablation summary")
    print("=" * 60)
    ok = sum(1 for r in results if r["status"] == "ok")
    err = sum(1 for r in results if r["status"] == "error")
    for r in results:
        status = "OK  " if r["status"] == "ok" else "FAIL"
        print(f"  [{status}] {r['config']}  ({r['elapsed']:.1f}s)")
    print(f"\n  Completed: {ok}/{len(results)}  Failed: {err}")
    print("\nView results:  mlflow ui --backend-store-uri mlruns")

    return 0 if err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
