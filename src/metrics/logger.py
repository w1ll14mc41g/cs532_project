"""
Metrics logging and MLflow integration for StreamML pipeline.

This module provides:
  - MLflow experiment tracking for training metrics
  - Latency percentile calculation (p50, p99)
  - Throughput monitoring
  - Memory usage tracking
  - Custom metrics for SGDClassifier performance
  - Sink functions for Flink output streams

Design
------
Metrics logged at three levels:
  1. Training-time: Accuracy, buffer size, training duration (logged by training operator)
  2. Inference-time: Latency percentiles, throughput (logged periodically)
  3. End-to-end: End-to-end latency from source emission to prediction output

MLflow Integration
------------------
Each training step logs metrics to MLflow with the step number as the timestamp.
This allows tracking model improvement over time, especially across concept drift.
"""

from __future__ import annotations

import time
import pickle
import sys
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
import numpy as np

import mlflow
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from src.config import StreamMLConfig
from src.data.mnist_stream import InferencePrediction, ModelUpdate
try:
    import resource
    _HAS_RESOURCE = True
except ImportError:
    _HAS_RESOURCE = False


def _maxrss_to_mb(maxrss: float) -> float:
    """Convert resource.ru_maxrss to MiB across macOS and Linux."""
    if sys.platform == "darwin":
        return maxrss / (1024.0 * 1024.0)
    return maxrss / 1024.0


# Metric collectors
@dataclass
class LatencyTracker:
    """
    Track latency metrics for streaming predictions.
    
    Maintain sliding window of latencies to compute percentiles
    without storing entire history.
    
    Attributes:
        window_size: Maximum number of latency samples to keep
        latencies: Deque of recent latencies
    """
    window_size: int = 1000
    latencies: deque = field(default_factory=lambda: deque(maxlen=1000))
    
    def add(self, latency_ms: float) -> None:
        """Add new latency measurement"""
        self.latencies.append(latency_ms)
    
    def get_percentiles(self) -> Dict[str, float]:
        """
        Calculate latency percentiles.
        
        Returns:
            Dictionary with p50, p95, p99, and mean latencies
        """
        if not self.latencies:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
        
        latencies_array = np.array(self.latencies)
        return {
            "p50": float(np.percentile(latencies_array, 50)),
            "p95": float(np.percentile(latencies_array, 95)),
            "p99": float(np.percentile(latencies_array, 99)),
            "mean": float(np.mean(latencies_array)),
            "std": float(np.std(latencies_array)),
            "count": len(self.latencies)
        }
    
    def clear(self) -> None:
        """Clear all stored latencies."""
        self.latencies.clear()


@dataclass
class ThroughputTracker:
    """
    Track throughput (records/second) for streaming pipeline.
    
    Use sliding window to calculate both instantaneous and
    average throughput over time.
    """
    window_sec: float = 10.0
    _timestamps: deque = field(default_factory=deque)
    _counts: deque = field(default_factory=deque)
    
    def add(self, count: int = 1) -> None:
        """Add count records at current time"""
        current_time = time.time()
        self._timestamps.append(current_time)
        self._counts.append(count)
        
        # Remove old entries outside window
        while self._timestamps and self._timestamps[0] < current_time - self.window_sec:
            self._timestamps.popleft()
            self._counts.popleft()
    
    def get_throughput(self) -> float:
        """
        Calculate current throughput (records/second).
        
        Returns:
            Throughput in records per second over window
        """
        if not self._timestamps:
            return 0.0
        
        time_span = self._timestamps[-1] - self._timestamps[0]
        if time_span <= 0:
            return 0.0
        
        total_records = sum(self._counts)
        return total_records / time_span
    
    def get_instantaneous_throughput(self, interval_secs: float = 1.0) -> float:
        """
        Calculate instantaneous throughput over recent interval.
        
        Args:
            interval_secs: Time interval for instantaneous calculation
            
        Returns:
            Throughput in records per second over interval
        """
        curr_time = time.time()
        cutoff = curr_time - interval_secs
        
        # Sum counts from last interval
        total = 0
        for ts, count in zip(self._timestamps, self._counts):
            if ts >= cutoff:
                total += count
        
        return total / interval_secs if interval_secs > 0 else 0.0


class ModelPerformanceTracker:
    """
    Track SGDClassifier performance metrics over time.
    
    Compute accuracy, precision, recall, and F1 score on evaluation
    batches or sliding windows of predictions.
    """
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """
        Args:
            class_names: Names for classes 0-9 (default: str(i) for i in range(10))
        """
        self.class_names = class_names or [str(i) for i in range(10)]
        self.predictions: List[int] = []
        self.labels: List[int] = []
        self.max_history = 10000  # Keep last 10k predictions for evaluation
        
    def add_prediction(self, predicted: int, actual: int) -> None:
        """Add single prediction for later evaluation"""
        self.predictions.append(predicted)
        self.labels.append(actual)
        
        # Bound history size
        if len(self.predictions) > self.max_history:
            self.predictions = self.predictions[-self.max_history:]
            self.labels = self.labels[-self.max_history:]
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Calculate performance metrics on accumulated predictions.
        
        Returns:
            Dictionary with accuracy, precision, recall, f1 (macro averaged)
        """
        if not self.predictions:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        accuracy = accuracy_score(self.labels, self.predictions)
        
        # Calculate precision, recall, f1 (macro average)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.labels, 
            self.predictions, 
            average='macro',
            zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix of accumulated predictions."""
        if not self.predictions:
            return np.zeros((10, 10))
        return confusion_matrix(self.labels, self.predictions, labels=range(10))
    
    def clear(self) -> None:
        """Clear stored predictions."""
        self.predictions.clear()
        self.labels.clear()


# --------------------------------------------------------------------------- #
# MLflow logging utilities                                                     #
# --------------------------------------------------------------------------- #

class MLflowLogger:
    """
    MLflow logger for tracking experiment metrics.
    
    Handles experiment setup, run management, and metric logging
    with automatic step tracking.
    
    Usage:
        logger = MLflowLogger(config)
        logger.start_run()
        logger.log_training_metrics(step, accuracy, buffer_size, ...)
        logger.log_latency_metrics(latency_p50, latency_p99)
        logger.end_run()
    """
    
    def __init__(self, config: StreamMLConfig, experiment_name: str = "streamml"):
        """
        Args:
            config: StreamMLConfig with MLflow settings
            experiment_name: Name of MLflow experiment
        """
        self.config = config
        self.experiment_name = experiment_name
        self.run_id = None
        self._setup_experiment()
    
    def _setup_experiment(self) -> None:
        """Set up MLflow experiment and tracking URI."""
        # Set tracking URI (can be local or remote)
        if hasattr(self.config, 'mlflow_tracking_uri') and self.config.mlflow_tracking_uri:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
        
        # Create or get experiment
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(self.experiment_name)
        else:
            experiment_id = experiment.experiment_id
        
        mlflow.set_experiment(self.experiment_name)
    
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None) -> str:
        """
        Start new MLflow run.
        
        Args:
            run_name: Name for this run (default: timestamp-based)
            tags: Additional tags to attach to the run
            
        Returns:
            Run ID of started run
        """
        if run_name is None:
            run_name = f"streamml_{int(time.time())}"

        configured_run_id = getattr(self.config, "mlflow_run_id", None)
        if configured_run_id:
            active_run = mlflow.active_run()
            if active_run is not None and active_run.info.run_id != configured_run_id:
                mlflow.end_run(status="KILLED")
            elif active_run is not None:
                self.run_id = active_run.info.run_id
                if tags:
                    mlflow.set_tags(tags)
                return self.run_id

            run = mlflow.start_run(run_id=configured_run_id)
            self.run_id = run.info.run_id
            if tags:
                mlflow.set_tags(tags)
            return self.run_id

        active_run = mlflow.active_run()
        if active_run is not None:
            self.run_id = active_run.info.run_id
            if tags:
                mlflow.set_tags(tags)
            return self.run_id
        
        # Log configuration as parameters
        run = mlflow.start_run(run_name=run_name)
        self.run_id = run.info.run_id
        
        # Log configuration parameters
        mlflow.log_params({
            "eviction_policy": self.config.eviction_policy,
            "buffer_size": self.config.buffer_size,
            "training_interval_ms": self.config.training_interval_ms,
            "tokens_per_window": self.config.tokens_per_window,
            "window_size": self.config.window_size,
            "max_records": self.config.max_records,
            "drift_point": self.config.drift_point,
            "pre_drift_classes": str(self.config.pre_drift_classes),
            "post_drift_classes": str(self.config.post_drift_classes),
            "uncertainty_threshold": getattr(self.config, 'uncertainty_threshold', 0.5),
            "random_seed": self.config.random_seed
        })
        
        # Log tags if provided
        if tags:
            mlflow.set_tags(tags)
        
        return self.run_id
    
    def log_training_metrics(
        self,
        step: int,
        accuracy: float,
        buffer_size: int,
        labels_consumed: int,
        training_duration_ms: float,
        loss: Optional[float] = None
    ) -> None:
        """
        Log training-related metrics to MLflow.
        
        Args:
            step: Training step number
            accuracy: Accuracy on training batch
            buffer_size: Current replay buffer size
            labels_consumed: Number of labeled samples consumed in this step
            training_duration_ms: Time taken for training in milliseconds
            loss: Optional loss value if available
        """
        metrics = {
            "accuracy": accuracy,
            "training_accuracy": accuracy,
            "buffer_size": buffer_size,
            "labels_consumed": labels_consumed,
            "training_duration_ms": training_duration_ms,
            "labeling_throughput": labels_consumed / (training_duration_ms / 1000.0) if training_duration_ms > 0 else 0
        }
        
        if loss is not None:
            metrics["training_loss"] = loss
        
        mlflow.log_metrics(metrics, step=step)
    
    def log_inference_metrics(
        self,
        step: int,
        latency_p50: float,
        latency_p99: float,
        throughput: float,
        memory_mb: float
    ) -> None:
        """
        Log inference-related metrics to MLflow.
        
        Args:
            step: Step number (can be training step or inference batch)
            latency_p50: Median inference latency in milliseconds
            latency_p99: 99th percentile inference latency in milliseconds
            throughput: Pipeline throughput in records/second
            memory_mb: Memory usage in MB
        """
        mlflow.log_metrics({
            "latency_p50": latency_p50,
            "latency_p99": latency_p99,
            "inference_latency_p50_ms": latency_p50,
            "inference_latency_p99_ms": latency_p99,
            "pipeline_throughput": throughput,
            "memory_mb": memory_mb,
            "memory_usage_mb": memory_mb
        }, step=step)
    
    def log_end_to_end_metrics(
        self,
        step: int,
        end_to_end_latency_ms: float,
        prediction_confidence: float,
        is_correct: bool,
        uncertainty_score: float
    ) -> None:
        """
        Log per-prediction end-to-end metrics.
        
        Args:
            step: Sample index or step number
            end_to_end_latency_ms: Latency from source emission to prediction
            prediction_confidence: Model confidence for this prediction
            is_correct: Whether prediction matched true label
            uncertainty_score: Uncertainty score used for active learning
        """
        # Note: Logging per-prediction can be noisy; consider downsampling
        if step % 100 == 0:  # Log every 100th prediction
            mlflow.log_metrics({
                "end_to_end_latency_ms": end_to_end_latency_ms,
                "prediction_confidence": prediction_confidence,
                "uncertainty_score": uncertainty_score
            }, step=step)
            
            if is_correct:
                mlflow.log_metric("prediction_correct", 1.0, step=step)
            else:
                mlflow.log_metric("prediction_correct", 0.0, step=step)
    
    def log_model_performance(
        self,
        step: int,
        metrics: Dict[str, float],
        confusion_matrix: Optional[np.ndarray] = None
    ) -> None:
        """
        Log comprehensive model performance metrics.
        
        Args:
            step: Step number
            metrics: Dictionary of performance metrics
            confusion_matrix: Optional confusion matrix to log as artifact
        """
        mlflow.log_metrics(metrics, step=step)
        
        # Log confusion matrix as artifact if provided
        if confusion_matrix is not None and step % 50 == 0:  # Every 50 steps
            import tempfile
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 8))
            im = ax.imshow(confusion_matrix, interpolation='nearest', cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)
            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
            ax.set_title(f'Confusion Matrix - Step {step}')
            
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                plt.savefig(tmp.name, bbox_inches='tight')
                mlflow.log_artifact(tmp.name, artifact_path="confusion_matrices")
                plt.close()
    
    def log_memory_usage(self, step: int) -> None:
        try:
            if _HAS_RESOURCE:
                memory_mb = _maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            else:
                import psutil, os
                memory_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
            mlflow.log_metric("memory_mb", memory_mb, step=step)
        except Exception:
            pass
    def _get_memory_usage(self) -> float:
        try:
            if _HAS_RESOURCE:
                return _maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            else:
                import psutil, os
                return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            return 0.0
 
    def end_run(self) -> None:
        """End the current MLflow run."""
        if mlflow.active_run() is not None:
            mlflow.end_run()
    
    def __enter__(self):
        """Context manager entry."""
        self.start_run()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.end_run()


# Flink sink functions for metrics
class MetricsSink:
    """
    Flink sink function that collects and logs metrics from output stream.
    
    This sink can be attached to the predictions stream to collect
    real-time performance metrics.
    
    Usage:
        predictions_stream.add_sink(MetricsSink(config, logger))
    """
    
    def __init__(self, config: StreamMLConfig, mlflow_logger: Optional[MLflowLogger] = None):
        """
        Args:
            config: StreamMLConfig
            mlflow_logger: Optional MLflowLogger for remote tracking
        """
        self.config = config
        self.mlflow_logger = mlflow_logger
        self.latency_tracker = LatencyTracker(window_size=1000)
        self.throughput_tracker = ThroughputTracker(window_sec=10.0)
        self.performance_tracker = ModelPerformanceTracker()
        self.prediction_count = 0
        self.last_log_time = time.time()
        
    def open(self, runtime_context):
        """Initialize sink"""
        pass
    
    def invoke(self, prediction: InferencePrediction, context):
        """
        Process each prediction and update metrics.
        
        Args:
            prediction: InferencePrediction from the inference operator
            context: Flink runtime context
        """
        # Update trackers
        self.latency_tracker.add(prediction.latency_ms)
        self.throughput_tracker.add(1)
        self.performance_tracker.add_prediction(
            prediction.predicted_label, 
            prediction.true_label
        )
        self.prediction_count += 1
        
        # Log metrics periodically (every 100 predictions)
        if self.prediction_count % 100 == 0:
            self._log_metrics()
        
        # Optional: Print prediction for debugging
        if self.config.verbose and self.prediction_count % 10 == 0:
            print(f"[Metrics] Sample {prediction.idx}: "
                  f"Pred={prediction.predicted_label}, "
                  f"True={prediction.true_label}, "
                  f"Conf={prediction.confidence:.3f}, "
                  f"Latency={prediction.latency_ms:.1f}ms")
    
    def _log_metrics(self) -> None:
        """Log collected metrics"""
        latency_metrics = self.latency_tracker.get_percentiles()
        throughput = self.throughput_tracker.get_throughput()
        performance_metrics = self.performance_tracker.get_metrics()
        
        print("\n" + "="*60)
        print(f"[Metrics] Pipeline Statistics (after {self.prediction_count} predictions)")
        print("="*60)
        print(f"Latency (ms) - p50: {latency_metrics['p50']:.2f}, "
              f"p95: {latency_metrics['p95']:.2f}, "
              f"p99: {latency_metrics['p99']:.2f}")
        print(f"Throughput: {throughput:.2f} records/sec")
        print(f"Accuracy: {performance_metrics['accuracy']:.4f}")
        print(f"F1 Score: {performance_metrics['f1']:.4f}")
        print("="*60 + "\n")
        
        # Log to MLflow if available
        if self.mlflow_logger:
            self.mlflow_logger.log_inference_metrics(
                step=self.prediction_count,
                latency_p50=latency_metrics['p50'],
                latency_p99=latency_metrics['p99'],
                throughput=throughput,
                memory_mb=self._get_memory_usage()
            )
            self.mlflow_logger.log_model_performance(
                step=self.prediction_count,
                metrics=performance_metrics
            )
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            if _HAS_RESOURCE:
                return _maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            else:
                import psutil, os
                return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    
    def close(self):
        """Final log when sink is closed"""
        self._log_metrics()
        if self.mlflow_logger:
            self.mlflow_logger.end_run()


class ModelValidationSink:
    """
    Sink that validates model performance on a held-out test set.
    
    Periodically evaluates the model on a static test set to track
    generalization performance over time.
    """
    
    def __init__(
        self, 
        config: StreamMLConfig,
        X_test: np.ndarray,
        y_test: np.ndarray,
        mlflow_logger: Optional[MLflowLogger] = None,
        eval_interval: int = 500
    ):
        """
        Args:
            config: StreamMLConfig
            X_test: Test features
            y_test: Test labels
            mlflow_logger: Optional MLflowLogger
            eval_interval: Evaluate every N model updates
        """
        self.config = config
        self.X_test = X_test
        self.y_test = y_test
        self.mlflow_logger = mlflow_logger
        self.eval_interval = eval_interval
        self.update_count = 0
        
    def open(self, runtime_context):
        """Initialize the sink"""
        pass
    
    def invoke(self, model_update: ModelUpdate, context):
        """
        Evaluate model on test set periodically.
        
        Args:
            model_update: ModelUpdate from training operator
            context: Flink runtime context
        """
        self.update_count += 1
        
        # Evaluate every N updates
        if self.update_count % self.eval_interval == 0:
            model = pickle.loads(model_update.model_bytes)
            
            # Evaluate on test set
            predictions = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(
                self.y_test, predictions, average='macro', zero_division=0
            )
            
            print(f"\n[Validation] Step {model_update.step}:")
            print(f"  Test Accuracy: {accuracy:.4f}")
            print(f"  Test Precision: {precision:.4f}")
            print(f"  Test Recall: {recall:.4f}")
            print(f"  Test F1: {f1:.4f}\n")
            
            # Log to MLflow
            if self.mlflow_logger:
                self.mlflow_logger.log_model_performance(
                    step=model_update.step,
                    metrics={
                        "test_accuracy": accuracy,
                        "test_precision": precision,
                        "test_recall": recall,
                        "test_f1": f1
                    }
                )
    
    def close(self):
        """Close the sink."""
        pass


# Utility functions
def get_memory_usage_mb() -> float:
    """
    Get current process memory usage in MB.
    
    Returns:
        Memory usage in MB
    """
    try:
        if _HAS_RESOURCE:
            return _maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        else:
            import psutil, os
            return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def create_mlflow_logger_from_config(config: StreamMLConfig) -> MLflowLogger:
    """
    Create MLflowLogger from StreamMLConfig.
    
    Args:
        config: StreamMLConfig with MLflow settings
        
    Returns:
        Configured MLflowLogger
    """
    experiment_name = getattr(
        config,
        'mlflow_experiment_name',
        getattr(config, 'mlflow_experiment', 'streamml')
    )
    return MLflowLogger(config, experiment_name=experiment_name)
