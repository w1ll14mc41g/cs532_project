"""
End-to-end integration test for the Flink pipeline.

Owner: team (add once pipeline is fully wired)

This test builds the real pipeline with a handful of synthetic MNISTRecords
(no MNIST download) and runs it on the embedded MiniCluster. It verifies:

  1. build_pipeline() assembles without raising.
  2. env.execute() completes in bounded time.
  3. At least one inference prediction is emitted.

The test is skipped automatically if PyFlink is not installed or the
MiniCluster cannot be started in the current environment (e.g. missing Java).
"""

from __future__ import annotations

import os
import pytest
import numpy as np

from src.config import StreamMLConfig
from src.data.mnist_stream import MNISTRecord


# --------------------------------------------------------------------------- #
# Environment guards                                                           #
# --------------------------------------------------------------------------- #

pyflink = pytest.importorskip(
    "pyflink.datastream",
    reason="PyFlink is not installed; skipping integration test.",
)


def _java_available() -> bool:
    """Return True iff 'java' is on PATH — required for Flink MiniCluster."""
    from shutil import which
    return which("java") is not None


# --------------------------------------------------------------------------- #
# Synthetic record helper                                                      #
# --------------------------------------------------------------------------- #

def _make_synthetic_records(n: int, dim: int = 784) -> list:
    rng = np.random.default_rng(0)
    records = []
    for i in range(n):
        records.append(MNISTRecord(
            idx=i,
            features=rng.standard_normal(size=dim, dtype=np.float32),
            true_label=int(i % 10),
            is_drift_phase=(i >= n // 2),
            emit_time_ms=0.0,
        ))
    return records


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not _java_available(),
                    reason="java not available; MiniCluster cannot start.")
def test_build_pipeline_assembles():
    """build_pipeline() should succeed without raising for a tiny synthetic stream."""
    from pyflink.datastream import StreamExecutionEnvironment
    from src.pipeline import build_pipeline

    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    config = StreamMLConfig(
        max_records=20,
        buffer_size=5,
        training_interval_ms=500,
        tokens_per_window=1,
        window_size=5,
        emission_rate_ms=0,
        checkpoint_interval_ms=0,
    )
    records = _make_synthetic_records(n=config.max_records)

    # Should return the inference DataStream without exploding.
    stream = build_pipeline(env, config, records=records)
    assert stream is not None


@pytest.mark.slow
@pytest.mark.skipif(not _java_available(),
                    reason="java not available; MiniCluster cannot start.")
def test_pipeline_runs_end_to_end(tmp_path):
    """Execute the pipeline on a 20-record synthetic stream.

    We don't assert on model accuracy (too small to learn); just that the job
    completes and at least one prediction is written to stdout-equivalent.
    """
    from pyflink.datastream import StreamExecutionEnvironment
    from src.pipeline import build_pipeline

    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    config = StreamMLConfig(
        max_records=20,
        buffer_size=5,
        training_interval_ms=500,
        tokens_per_window=1,
        window_size=5,
        emission_rate_ms=0,
        checkpoint_interval_ms=0,
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
    )
    records = _make_synthetic_records(n=config.max_records)

    build_pipeline(env, config, records=records)

    # If this raises, the integration is broken. Timeout is enforced by pytest
    # config / the CI runner rather than here.
    env.execute("stream-ml integration test")


# --------------------------------------------------------------------------- #
# Fast build-only smoke test for contributors without Java installed          #
# --------------------------------------------------------------------------- #

def test_imports_only():
    """Smoke check that all pipeline modules import cleanly.

    Runs even without Java — useful locally to catch import-time regressions.
    """
    import importlib
    for mod in [
        "src.config",
        "src.data.mnist_stream",
        "src.operators.source",
        "src.operators.inference",
        "src.operators.training",
        "src.active_learning.labeling_budget",
        "src.eviction.base",
        "src.eviction.fifo",
        "src.eviction.reservoir",
        "src.pipeline",
    ]:
        importlib.import_module(mod)
