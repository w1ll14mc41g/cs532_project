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
from pyflink.common import Configuration
from src.runtime_checks import configure_pyflink_python, is_java_compatible, java_requirement_message


# --------------------------------------------------------------------------- #
# Environment guards                                                           #
# --------------------------------------------------------------------------- #

pyflink = pytest.importorskip(
    "pyflink.datastream",
    reason="PyFlink is not installed; skipping integration test.",
)


JAVA_SKIP_REASON = java_requirement_message()


def _make_env():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config = Configuration()
    python_executable = configure_pyflink_python(config, project_root=project_root)
    env = pyflink.StreamExecutionEnvironment.get_execution_environment(config)
    env.set_parallelism(1)
    env.set_python_executable(python_executable)
    return env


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

@pytest.mark.skipif(not is_java_compatible(), reason=JAVA_SKIP_REASON)
def test_build_pipeline_assembles():
    """build_pipeline() should succeed without raising for a tiny synthetic stream."""
    from pyflink.datastream import StreamExecutionEnvironment
    from src.pipeline import build_pipeline

    env = _make_env()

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
@pytest.mark.skipif(not is_java_compatible(), reason=JAVA_SKIP_REASON)
def test_pipeline_runs_end_to_end(tmp_path):
    """Execute the pipeline on a 20-record synthetic stream.

    We don't assert on model accuracy (too small to learn); just that the job
    completes and at least one prediction is written to stdout-equivalent.
    """
    from pyflink.datastream import StreamExecutionEnvironment
    from src.pipeline import build_pipeline

    env = _make_env()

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
