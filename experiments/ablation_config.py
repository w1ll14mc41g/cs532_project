"""
Ablation sweep configurations for stream-ml.

Every dict in ``ABLATION_GRID`` is a set of overrides applied on top of
``BASE_CONFIG`` via ``StreamMLConfig.override(**kwargs)``. The runner
(``run_ablation.py``) iterates over the resulting configs, executing one
Flink job per configuration and recording metrics to MLflow.

Ablation dimensions (from the README)
-------------------------------------
eviction_policy      : "fifo" vs "reservoir"           (memory policy)
buffer_size          : 250 vs 500                      (memory vs accuracy)
tokens_per_window /
window_size          : 1/10, 2/10, 1/20                (labeling budget rate)
training_interval_ms : 3_000 / 5_000 / 10_000 ms       (scheduling policy)
"""

from __future__ import annotations

from typing import Dict, List

from src.config import StreamMLConfig


# --------------------------------------------------------------------------- #
# Base configuration used for all ablation runs                               #
# --------------------------------------------------------------------------- #
# NOTE: max_records is reduced vs. the full 70 000 MNIST set so each run
#       completes in a reasonable time on a laptop MiniCluster.

BASE_CONFIG = StreamMLConfig(
    max_records            = 10_000,
    emission_rate_ms       = 0,           # emit as fast as downstream can consume
    eviction_policy        = "fifo",
    buffer_size            = 500,
    mini_batch_size        = 64,
    tokens_per_window      = 1,
    window_size            = 10,
    training_interval_ms   = 5_000,
    mlflow_experiment_name = "stream-ml-ablation",
    random_seed            = 42,
)


# --------------------------------------------------------------------------- #
# Grid: each dict is merged into BASE_CONFIG via override()                   #
# --------------------------------------------------------------------------- #

ABLATION_GRID: List[Dict] = [
    # ---- Eviction policy × buffer size (4 runs) ----
    {"eviction_policy": "fifo",      "buffer_size": 500,
     "mlflow_run_name": "eviction=fifo_buf=500"},
    {"eviction_policy": "reservoir", "buffer_size": 500,
     "mlflow_run_name": "eviction=reservoir_buf=500"},
    {"eviction_policy": "fifo",      "buffer_size": 250,
     "mlflow_run_name": "eviction=fifo_buf=250"},
    {"eviction_policy": "reservoir", "buffer_size": 250,
     "mlflow_run_name": "eviction=reservoir_buf=250"},

    # ---- Labeling budget rate (3 runs) ----
    {"tokens_per_window": 1, "window_size": 10,
     "mlflow_run_name": "budget=1per10"},
    {"tokens_per_window": 2, "window_size": 10,
     "mlflow_run_name": "budget=2per10"},
    {"tokens_per_window": 1, "window_size": 20,
     "mlflow_run_name": "budget=1per20"},

    # ---- Training timer interval (3 runs) ----
    {"training_interval_ms": 3_000,  "mlflow_run_name": "timer=3000ms"},
    {"training_interval_ms": 5_000,  "mlflow_run_name": "timer=5000ms"},
    {"training_interval_ms": 10_000, "mlflow_run_name": "timer=10000ms"},
]


def build_ablation_configs() -> List[StreamMLConfig]:
    """Return one ``StreamMLConfig`` per ablation grid entry.

    Each config is derived from ``BASE_CONFIG`` via ``override(**kwargs)``.
    """
    return [BASE_CONFIG.override(**overrides) for overrides in ABLATION_GRID]
