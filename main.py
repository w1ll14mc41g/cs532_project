"""
CLI entry point for the stream-ml continual learning pipeline.

Owner: Nibedita Biswal

Usage
-----
    # Default settings
    python main.py

    # Reservoir eviction, smaller buffer, faster training timer
    python main.py --eviction reservoir --buffer-size 250 --timer 3000

    # Tight labeling budget: 1 label per 20 arrivals
    python main.py --tokens 1 --window 20

    # Show all options
    python main.py --help
"""

from __future__ import annotations

import argparse
import sys

from src.config import StreamMLConfig
from src.pipeline import run
from src.runtime_checks import RuntimeDependencyError, require_java_compatible


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stream-ml",
        description="Stream-Based Continual Learning on MNIST via PyFlink.",
    )

    # ---- Replay buffer / eviction ----
    parser.add_argument(
        "--eviction",
        choices=["fifo", "reservoir"],
        default=None,
        help="Replay buffer eviction policy (default: config value).",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=None,
        help="Maximum entries in the ListState replay buffer.",
    )

    # ---- Training timer ----
    parser.add_argument(
        "--timer",
        type=int,
        default=None,
        dest="training_interval_ms",
        help="ProcessingTimeTimer interval in milliseconds between partial_fit calls.",
    )

    # ---- Labeling budget ----
    parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        dest="tokens_per_window",
        help="K – number of labels released per replenishment window.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=None,
        dest="window_size",
        help="N – number of arrivals that trigger one token replenishment.",
    )

    # ---- Stream source ----
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Total MNIST records to stream (default: full dataset = 70000).",
    )
    parser.add_argument(
        "--emission-rate-ms",
        type=int,
        default=None,
        help="Simulated delay between source emissions in ms (0 = no delay).",
    )

    # ---- Flink ----
    parser.add_argument(
        "--parallelism",
        type=int,
        default=None,
        help="Flink operator parallelism (keep at 1 for local MiniCluster).",
    )
    parser.add_argument(
        "--checkpoint-interval-ms",
        type=int,
        default=None,
        dest="checkpoint_interval_ms",
        help="Flink checkpoint interval in milliseconds (0 disables checkpointing).",
    )

    # ---- Misc ----
    parser.add_argument(
        "--cache-dir",
        default="mnist_cache",
        help="Directory to cache the downloaded MNIST dataset.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )

    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> StreamMLConfig:
    """Build a StreamMLConfig, overriding only fields the user explicitly set."""
    overrides = {}
    if args.eviction is not None:
        overrides["eviction_policy"] = args.eviction
    if args.buffer_size is not None:
        overrides["buffer_size"] = args.buffer_size
    if args.training_interval_ms is not None:
        overrides["training_interval_ms"] = args.training_interval_ms
    if args.tokens_per_window is not None:
        overrides["tokens_per_window"] = args.tokens_per_window
    if args.window_size is not None:
        overrides["window_size"] = args.window_size
    if args.max_records is not None:
        overrides["max_records"] = args.max_records
    if args.emission_rate_ms is not None:
        overrides["emission_rate_ms"] = args.emission_rate_ms
    if args.parallelism is not None:
        overrides["parallelism"] = args.parallelism
    if args.checkpoint_interval_ms is not None:
        overrides["checkpoint_interval_ms"] = args.checkpoint_interval_ms
    if args.verbose:
        overrides["verbose"] = True

    base = StreamMLConfig()
    return base.override(**overrides) if overrides else base


def main(argv=None) -> int:
    args = parse_args(argv)
    config = build_config(args)

    try:
        require_java_compatible()
        print("[main] Effective configuration:")
        for key, value in config.as_dict().items():
            print(f"  {key} = {value}")
        print()
        run(config, cache_dir=args.cache_dir)
    except RuntimeDependencyError as exc:
        print(f"[main] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
