import pytest

mlflow = pytest.importorskip("mlflow")
from mlflow.tracking import MlflowClient

from src.config import StreamMLConfig
from src.metrics.logger import MLflowLogger, _maxrss_to_mb
from experiments.plot_results import load_first_metric_history


def test_mlflow_logger_writes_plot_metric_contract(tmp_path):
    tracking_uri = str(tmp_path / "mlruns")
    config = StreamMLConfig(
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name="metric-contract-test",
        mlflow_run_name="metric-contract-run",
    )

    logger = MLflowLogger(config, experiment_name=config.mlflow_experiment_name)
    run_id = logger.start_run(run_name=config.mlflow_run_name)
    try:
        logger.log_training_metrics(
            step=1,
            accuracy=0.75,
            buffer_size=8,
            labels_consumed=8,
            training_duration_ms=20.0,
        )
        logger.log_inference_metrics(
            step=100,
            latency_p50=3.0,
            latency_p99=9.0,
            throughput=250.0,
            memory_mb=128.0,
        )
    finally:
        logger.end_run()

    mlflow.set_tracking_uri(tracking_uri)
    run = MlflowClient().get_run(run_id)

    assert run.data.metrics["accuracy"] == 0.75
    assert run.data.metrics["training_accuracy"] == 0.75
    assert run.data.metrics["latency_p50"] == 3.0
    assert run.data.metrics["latency_p99"] == 9.0
    assert run.data.metrics["pipeline_throughput"] == 250.0
    assert run.data.metrics["memory_mb"] == 128.0


def test_mlflow_logger_reuses_configured_run_id_over_implicit_active_run(tmp_path):
    tracking_uri = str(tmp_path / "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("shared-run-test")

    with mlflow.start_run(run_name="target") as target:
        target_run_id = target.info.run_id

    stale = mlflow.start_run(run_name="stale-active-run")
    assert stale.info.run_id != target_run_id

    config = StreamMLConfig(
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name="shared-run-test",
        mlflow_run_id=target_run_id,
    )
    logger = MLflowLogger(config, experiment_name=config.mlflow_experiment_name)
    try:
        run_id = logger.start_run(run_name="ignored")
        assert run_id == target_run_id
        assert mlflow.active_run().info.run_id == target_run_id
    finally:
        logger.end_run()


def test_resource_maxrss_conversion_is_platform_aware(monkeypatch):
    monkeypatch.setattr("src.metrics.logger.sys.platform", "darwin")
    assert _maxrss_to_mb(1048576) == 1.0

    monkeypatch.setattr("src.metrics.logger.sys.platform", "linux")
    assert _maxrss_to_mb(1024) == 1.0


def test_plotter_reads_legacy_training_accuracy(tmp_path):
    tracking_uri = str(tmp_path / "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("legacy-metric-test")
    with mlflow.start_run(run_name="legacy") as run:
        mlflow.log_metric("training_accuracy", 0.6, step=5)

    hist = load_first_metric_history(
        run.info.run_id,
        ["accuracy", "training_accuracy"],
        tracking_uri,
    )

    assert hist["step"].tolist() == [5]
    assert hist["value"].tolist() == [0.6]
