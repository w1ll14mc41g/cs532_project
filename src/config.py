"""
Central configuration for the Stream-Based Continual Learning pipeline.

Every knob that has a measurable downstream effect on model behaviour or
system performance is declared here.  The dataclass is passed through the
entire job so that ablation experiments only need to swap one object.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class StreamMLConfig:
    """All tuneable parameters for the stream-ml Flink job.

    System concerns map to parameters as follows:

    Concurrency
    -----------
    parallelism       : Flink task-slot count.  1 for local MiniCluster testing.

    Memory Management
    -----------------
    buffer_size       : Maximum entries in the ListState replay buffer per key.
    eviction_policy   : "fifo" (deterministic) or "reservoir" (probabilistic).
    mini_batch_size   : Records drawn from the buffer on each training step.

    Scheduling
    ----------
    training_interval_ms : ProcessingTimeTimer period (ms) between partial_fit
                           calls inside the KeyedProcessFunction.
    emission_rate_ms     : Simulated inter-record delay at the source (ms).

    Active Learning
    ---------------
    tokens_per_window  : K – labels allowed per window of arrivals.
    window_size        : N – arrivals that replenish one token.
    """

    # ------------------------------------------------------------------ #
    # Stream source                                                         #
    # ------------------------------------------------------------------ #
    emission_rate_ms: int = 10
    """Milliseconds of simulated delay between emitted MNIST records."""

    max_records: int = 70_000
    """Total MNIST records to stream (full dataset = 70 000)."""

    # ------------------------------------------------------------------ #
    # Concept drift simulation (numpy class-distribution reordering)       #
    # ------------------------------------------------------------------ #
    drift_fraction: float = 0.5
    """Fraction of the stream at which concept drift is injected.
    Records 0..drift_point-1 use pre_drift_classes; the rest use
    post_drift_classes."""

    pre_drift_classes: Tuple[int, ...] = (0, 1, 2, 3, 4)
    """Digit classes presented in the first half of the stream."""

    post_drift_classes: Tuple[int, ...] = (5, 6, 7, 8, 9)
    """Digit classes presented in the second half of the stream (after drift)."""

    # ------------------------------------------------------------------ #
    # Replay buffer (Flink ListState)                                       #
    # ------------------------------------------------------------------ #
    buffer_size: int = 500
    """Maximum number of labeled samples stored in ListState.
    When the buffer is full the eviction_policy is invoked."""

    eviction_policy: str = "fifo"
    """Eviction policy to use when the replay buffer is full.
    Choices: "fifo" | "reservoir"."""

    mini_batch_size: int = 64
    """Number of samples drawn from the replay buffer for each partial_fit call."""

    # ------------------------------------------------------------------ #
    # Labeling budget – token bucket (Flink ValueState)                    #
    # ------------------------------------------------------------------ #
    tokens_per_window: int = 1
    """K – number of labels released per replenishment window."""

    window_size: int = 10
    """N – number of record arrivals that trigger one token replenishment."""

    # ------------------------------------------------------------------ #
    # Training trigger scheduler (ProcessingTimeTimer)                      #
    # ------------------------------------------------------------------ #
    training_interval_ms: int = 5_000
    """Interval in milliseconds between ProcessingTimeTimer firings.
    On each firing a mini-batch is drawn from ListState and
    SGDClassifier.partial_fit() is called."""

    # ------------------------------------------------------------------ #
    # Model (scikit-learn SGDClassifier)                                   #
    # ------------------------------------------------------------------ #
    sgd_loss: str = "modified_huber"
    """Loss function for SGDClassifier.

    ``modified_huber`` is used instead of ``hinge`` because it exposes
    ``predict_proba()``, which modAL's ``UncertaintySampler`` requires for
    its least-confidence scoring.  ``modified_huber`` still produces a linear
    classifier and supports ``partial_fit()`` identically to ``hinge``.
    """

    sgd_learning_rate: str = "optimal"
    """Learning-rate schedule for SGDClassifier."""

    sgd_alpha: float = 1e-4
    """Regularisation term for SGDClassifier."""

    n_classes: int = 10
    """Number of MNIST digit classes (0-9)."""

    random_seed: int = 42
    """Global random seed for reproducibility."""

    # ------------------------------------------------------------------ #
    # MLflow                                                               #
    # ------------------------------------------------------------------ #
    mlflow_experiment_name: str = "stream-ml"
    """MLflow experiment name (created if it does not exist)."""

    mlflow_run_name: str = "default-run"
    """Human-readable name for the current MLflow run."""

    mlflow_tracking_uri: str = "mlruns"
    """Local directory used as the MLflow tracking store."""

    mlflow_run_id: Optional[str] = None
    """Existing MLflow run id reused by Flink worker operators."""

    # ------------------------------------------------------------------ #
    # Flink execution                                                       #
    # ------------------------------------------------------------------ #
    parallelism: int = 1
    """Flink operator parallelism.  Keep at 1 for local MiniCluster runs."""

    checkpoint_interval_ms: int = 0
    """Flink checkpointing interval in milliseconds (0 = disabled).

    Disabled by default for local MiniCluster runs because the current
    Python-collection source setup is intended for finite local execution
    rather than checkpoint/recovery cycles.
    """
    
    # ------------------------------------------------------------------ #
    # Logging                                                               #
    # ------------------------------------------------------------------ #
    verbose: bool = False
    """When True, enables debugging prints for the logger"""
    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #
    @property
    def drift_point(self) -> int:
        """Absolute record index at which concept drift is injected."""
        return int(self.max_records * self.drift_fraction)

    def as_dict(self) -> dict:
        """Return the configuration as a plain dict (for MLflow param logging)."""
        return dataclasses.asdict(self)

    def override(self, **kwargs) -> "StreamMLConfig":
        """Return a shallow copy with the given fields overridden.

        Useful for ablation sweeps::

            base = StreamMLConfig()
            cfg  = base.override(eviction_policy="reservoir", buffer_size=250)
        """
        return dataclasses.replace(self, **kwargs)


    # Training configuration
    train_interval_ms: int = 5000  # Milliseconds
    """Training timer interval in milliseconds (fires partial_fit)."""

    # Active learning / labeling budget configuration
    # Min uncertainty score required to label sample (0.0-1.0)
    uncertainty_threshold: float = 0.5

    uncertainty_method: str = "margin"
    # uncertainty_method: str = "entropy"
    # uncertainty_method: str = "least_confidence"
