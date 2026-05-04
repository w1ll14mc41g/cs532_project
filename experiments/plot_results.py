"""
Plot MLflow ablation results.

Produces the figures required by the final report:
  - accuracy_curves.png       : accuracy over training steps, one line per run
  - latency_comparison.png    : p50 / p99 inference latency per run
  - throughput_comparison.png : pipeline throughput (records/sec) per run
  - buffer_size_over_time.png : replay buffer occupancy over training steps
  - memory_usage_over_time.png: process RSS memory (MiB) over training steps

Usage
-----
    # Display interactively
    python experiments/plot_results.py

    # Save PNGs to a directory
    python experiments/plot_results.py --output experiments/plots

    # Highlight a specific ablation dimension
    python experiments/plot_results.py --compare eviction
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

try:
    import mlflow
    from mlflow.tracking import MlflowClient
except ImportError:
    print("ERROR: mlflow not installed.  Run: pip install mlflow")
    sys.exit(1)


# --------------------------------------------------------------------------- #
# MLflow data loading                                                          #
# --------------------------------------------------------------------------- #

def load_runs(
    experiment_name: str = "stream-ml-ablation",
    tracking_uri: str = "mlruns",
) -> pd.DataFrame:
    """Load finished runs from the given MLflow experiment as a DataFrame."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"[plot] No experiment named '{experiment_name}' in {tracking_uri}.")
        print("[plot] Run 'python experiments/run_ablation.py' first.")
        sys.exit(1)

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attribute.start_time ASC"],
    )
    if not runs:
        print("[plot] No finished runs found.")
        sys.exit(1)

    rows = []
    for run in runs:
        row = {
            "run_id":    run.info.run_id,
            "run_name":  run.data.tags.get("mlflow.runName", run.info.run_id[:8]),
            "status":    run.info.status,
        }
        row.update({f"param_{k}":  v for k, v in run.data.params.items()})
        row.update({f"metric_{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def load_metric_history(
    run_id: str,
    metric_name: str,
    tracking_uri: str = "mlruns",
) -> pd.DataFrame:
    """Load the full history of one metric for a single run."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    history = client.get_metric_history(run_id, metric_name)
    if not history:
        return pd.DataFrame(columns=["step", "value", "timestamp"])
    return pd.DataFrame(
        [{"step": m.step, "value": m.value, "timestamp": m.timestamp}
         for m in history]
    ).sort_values("step")


def load_first_metric_history(
    run_id: str,
    metric_names: List[str],
    tracking_uri: str = "mlruns",
) -> pd.DataFrame:
    """Load the first non-empty metric history from a compatibility list."""
    for metric_name in metric_names:
        hist = load_metric_history(run_id, metric_name, tracking_uri)
        if not hist.empty:
            return hist
    return pd.DataFrame(columns=["step", "value", "timestamp"])


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

_COLORS = plt.cm.tab10.colors  # type: ignore[attr-defined]


def _savefig(fig, output_dir: Optional[Path], filename: str) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved -> {path}")
    else:
        plt.show()
    plt.close(fig)


def _metric_value(row, *metric_names: str) -> float:
    """Return a metric value, accepting canonical names and older aliases."""
    for metric_name in metric_names:
        value = row.get(f"metric_{metric_name}", float("nan"))
        if pd.notna(value):
            return value
    return float("nan")


def _show_no_data(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #

def plot_accuracy_curves(runs_df, tracking_uri, output_dir=None, filter_names=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    plotted = 0
    for i, (_, row) in enumerate(runs_df.iterrows()):
        name = row["run_name"]
        if filter_names and name not in filter_names:
            continue
        try:
            hist = load_first_metric_history(
                row["run_id"],
                ["accuracy", "training_accuracy"],
                tracking_uri,
            )
        except Exception:
            continue
        if hist.empty:
            continue
        ax.plot(hist["step"], hist["value"], label=name,
                color=_COLORS[i % len(_COLORS)], linewidth=1.5, alpha=0.85)
        plotted += 1

    ax.set_xlabel("Training step")
    ax.set_ylabel("Mini-batch accuracy")
    ax.set_title("Accuracy over time (continual learning under concept drift)")
    if plotted:
        ax.legend(fontsize=8, loc="lower right")
    else:
        _show_no_data(ax, "No accuracy metrics found")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, output_dir, "accuracy_curves.png")


def plot_latency_comparison(runs_df, output_dir=None):
    names, p50, p99 = [], [], []
    for _, row in runs_df.iterrows():
        names.append(row["run_name"])
        p50.append(_metric_value(row, "latency_p50", "inference_latency_p50_ms"))
        p99.append(_metric_value(row, "latency_p99", "inference_latency_p99_ms"))

    x = range(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.2), 5))
    ax.bar([i - w / 2 for i in x], p50, w, label="p50", color="#4C72B0")
    ax.bar([i + w / 2 for i in x], p99, w, label="p99", color="#DD8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Inference latency by configuration (p50 and p99)")
    if all(pd.isna(v) for v in p50 + p99):
        _show_no_data(ax, "No latency metrics found")
    else:
        ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _savefig(fig, output_dir, "latency_comparison.png")


def plot_throughput_comparison(runs_df, output_dir=None):
    names, values = [], []
    for _, row in runs_df.iterrows():
        names.append(row["run_name"])
        values.append(_metric_value(row, "pipeline_throughput", "throughput"))

    x = range(len(names))
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.2), 5))
    ax.bar(x, values, color="#55A868")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Records / second")
    ax.set_title("Pipeline throughput by configuration")
    if all(pd.isna(v) for v in values):
        _show_no_data(ax, "No throughput metrics found")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _savefig(fig, output_dir, "throughput_comparison.png")


def plot_buffer_size(runs_df, tracking_uri, output_dir=None, filter_names=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    plotted = 0
    for i, (_, row) in enumerate(runs_df.iterrows()):
        name = row["run_name"]
        if filter_names and name not in filter_names:
            continue
        try:
            hist = load_metric_history(row["run_id"], "buffer_size", tracking_uri)
        except Exception:
            continue
        if hist.empty:
            continue
        ax.plot(hist["step"], hist["value"], label=name,
                color=_COLORS[i % len(_COLORS)], linewidth=1.5, alpha=0.85)
        plotted += 1

    ax.set_xlabel("Training step")
    ax.set_ylabel("Replay buffer size (samples)")
    ax.set_title("Replay buffer occupancy over time")
    if plotted:
        ax.legend(fontsize=8)
    else:
        _show_no_data(ax, "No buffer metrics found")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, output_dir, "buffer_size_over_time.png")


def plot_memory_usage(runs_df, tracking_uri, output_dir=None, filter_names=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    plotted = 0
    for i, (_, row) in enumerate(runs_df.iterrows()):
        name = row["run_name"]
        if filter_names and name not in filter_names:
            continue
        try:
            hist = load_first_metric_history(
                row["run_id"],
                ["memory_mb", "memory_usage_mb"],
                tracking_uri,
            )
        except Exception:
            continue
        if hist.empty:
            continue
        ax.plot(hist["step"], hist["value"], label=name,
                color=_COLORS[i % len(_COLORS)], linewidth=1.5, alpha=0.85)
        plotted += 1

    ax.set_xlabel("Training step")
    ax.set_ylabel("Memory (MiB, RSS)")
    ax.set_title("Process memory usage over time")
    if plotted:
        ax.legend(fontsize=8)
    else:
        _show_no_data(ax, "No memory metrics found")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, output_dir, "memory_usage_over_time.png")


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot stream-ml MLflow results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--experiment",   default="stream-ml-ablation",
                        help="MLflow experiment name.")
    parser.add_argument("--tracking-uri", default="mlruns",
                        help="MLflow tracking directory.")
    parser.add_argument("--output",       default=None,
                        help="Directory to save PNGs (default: display).")
    parser.add_argument("--compare",
                        choices=["eviction", "timer", "budget", "all"],
                        default="all",
                        help="Which ablation dimension to highlight.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output) if args.output else None

    print(f"[plot] Loading runs from experiment '{args.experiment}' …")
    runs_df = load_runs(args.experiment, args.tracking_uri)
    print(f"[plot] Found {len(runs_df)} finished runs.")

    filter_names: Optional[List[str]] = None
    if args.compare == "eviction":
        filter_names = [n for n in runs_df["run_name"] if "eviction" in n]
    elif args.compare == "timer":
        filter_names = [n for n in runs_df["run_name"] if "timer" in n]
    elif args.compare == "budget":
        filter_names = [n for n in runs_df["run_name"] if "budget" in n]

    plot_accuracy_curves(runs_df, args.tracking_uri, output_dir, filter_names)
    plot_latency_comparison(runs_df, output_dir)
    plot_throughput_comparison(runs_df, output_dir)
    plot_buffer_size(runs_df, args.tracking_uri, output_dir, filter_names)
    plot_memory_usage(runs_df, args.tracking_uri, output_dir, filter_names)

    print("[plot] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
