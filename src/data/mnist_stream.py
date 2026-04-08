"""
MNIST data loading and concept-drift simulation.

Owner: Nibedita Biswal
Responsibility: Flink source operator, MNIST stream simulation,
                concept drift scheduling via numpy.

This module provides:

  load_mnist(cache_dir)
      Downloads MNIST via scikit-learn's fetch_openml and returns
      (X, y) as numpy arrays.

  build_stream_records(X, y, config)
      Applies numpy-based class-distribution reordering to simulate concept
      drift mid-stream and returns an ordered list of MNISTRecord objects
      that will be fed into the Flink from_collection() source.

The drift strategy
------------------
  * Pre-drift  (records 0 .. drift_point-1):  only digits in
    config.pre_drift_classes are emitted, sampled uniformly.
  * Post-drift (records drift_point .. max_records-1): only digits in
    config.post_drift_classes are emitted, sampled uniformly.

This simulates a distribution shift that lets the team compare a frozen
baseline (no continual learning) against the full pipeline.
"""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

from src.config import StreamMLConfig


# --------------------------------------------------------------------------- #
# Data records                                                                 #
# --------------------------------------------------------------------------- #

@dataclass
class MNISTRecord:
    """A single record flowing through the Flink source operator.

    Fields
    ------
    idx          : Global sequence index of this record in the stream.
    features     : Flattened, normalised pixel vector (shape (784,), float32).
    true_label   : Ground-truth digit class (0-9).
    is_drift_phase : True once the concept drift point has been passed.
    emit_time_ms : Wall-clock timestamp (ms) assigned at source emission time.
                   Used later to compute end-to-end latency.
    """
    idx: int
    features: np.ndarray
    true_label: int
    is_drift_phase: bool
    emit_time_ms: float = 0.0


@dataclass
class LabeledSample:
    """A sample selected by the token-bucket labeling budget.

    Flows from the inference operator to the training operator via a
    Flink side output (OutputTag).
    """
    features: np.ndarray
    true_label: int
    arrival_idx: int
    uncertainty_score: float
    source_time_ms: float = 0.0
    """Wall-clock timestamp (ms) copied from ``MNISTRecord.emit_time_ms``.
    Used by the training operator to compute accurate end-to-end latency."""


@dataclass
class InferencePrediction:
    """The main output record from the inference operator."""
    idx: int
    predicted_label: int
    true_label: int
    confidence: float   # |decision_function| for the winning class
    is_labeled: bool    # whether a label token was consumed for this record
    latency_ms: float   # processing latency from source emit to prediction


@dataclass
class ModelUpdate:
    """Serialised model weights broadcast from the training operator back
    to the inference operator via a Flink BroadcastStream.

    The model is pickled so that it survives Flink's serialisation layer.
    The ``step`` counter lets the inference operator discard stale updates.
    """
    model_bytes: bytes    # pickle.dumps(SGDClassifier instance)
    step: int             # training step counter
    accuracy: float       # mini-batch accuracy at this step
    timestamp_ms: float   # wall-clock ms when the update was produced


# --------------------------------------------------------------------------- #
# MNIST loading                                                                #
# --------------------------------------------------------------------------- #

def load_mnist(
    cache_dir: str = "mnist_cache",
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Download (or load from cache) the full MNIST dataset.

    Parameters
    ----------
    cache_dir : str
        Directory used to persist the downloaded arrays so that subsequent
        runs skip the network call.
    normalize : bool
        If True, features are scaled to zero mean and unit variance using
        StandardScaler fitted on the full dataset.

    Returns
    -------
    X : np.ndarray of shape (70000, 784), dtype float32
    y : np.ndarray of shape (70000,),    dtype int32
    """
    cache_path = Path(cache_dir) / "mnist.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as fh:
            X, y = pickle.load(fh)
        return X, y

    print("[mnist_stream] Downloading MNIST via fetch_openml – this may take a minute …")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(np.int32)

    if normalize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump((X, y), fh, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[mnist_stream] MNIST cached to {cache_path}")
    return X, y


# --------------------------------------------------------------------------- #
# Drift simulation                                                             #
# --------------------------------------------------------------------------- #

def _sample_class_subset(
    X: np.ndarray,
    y: np.ndarray,
    classes: Tuple[int, ...],
    n: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw n samples uniformly from the records whose label is in *classes*.

    Parameters
    ----------
    X, y   : Full MNIST arrays.
    classes : Digit classes to include.
    n      : Number of records to draw.
    rng    : NumPy random generator (for reproducibility).

    Returns
    -------
    X_sub, y_sub : Sampled arrays of shape (n, 784) and (n,).
    """
    mask = np.isin(y, classes)
    idxs = np.where(mask)[0]
    chosen = rng.choice(idxs, size=n, replace=(n > len(idxs)))
    return X[chosen], y[chosen]


def build_stream_records(
    X: np.ndarray,
    y: np.ndarray,
    config: StreamMLConfig,
) -> List[MNISTRecord]:
    """Build the ordered list of MNISTRecord objects that the Flink source
    will emit.

    Concept drift is simulated using numpy by reordering class distributions
    mid-stream:
      - Records 0 .. drift_point-1  draw only from pre_drift_classes (0-4).
      - Records drift_point .. end  draw only from post_drift_classes (5-9).

    Parameters
    ----------
    X, y   : Full MNIST arrays (from load_mnist).
    config : StreamMLConfig controlling drift parameters.

    Returns
    -------
    List of MNISTRecord in streaming order, length = config.max_records.
    """
    rng = np.random.default_rng(config.random_seed)

    drift_point = config.drift_point
    n_pre  = drift_point
    n_post = config.max_records - drift_point

    X_pre, y_pre = _sample_class_subset(
        X, y, config.pre_drift_classes,  n_pre,  rng
    )
    X_post, y_post = _sample_class_subset(
        X, y, config.post_drift_classes, n_post, rng
    )

    # Shuffle within each phase so class order within a phase is random.
    pre_perm  = rng.permutation(n_pre)
    post_perm = rng.permutation(n_post)
    X_pre,  y_pre  = X_pre[pre_perm],   y_pre[pre_perm]
    X_post, y_post = X_post[post_perm], y_post[post_perm]

    records: List[MNISTRecord] = []

    for i in range(n_pre):
        records.append(MNISTRecord(
            idx=i,
            features=X_pre[i],
            true_label=int(y_pre[i]),
            is_drift_phase=False,
        ))

    for j in range(n_post):
        records.append(MNISTRecord(
            idx=drift_point + j,
            features=X_post[j],
            true_label=int(y_post[j]),
            is_drift_phase=True,
        ))

    return records


# --------------------------------------------------------------------------- #
# Convenience wrapper used by tests and pipeline.py                           #
# --------------------------------------------------------------------------- #

def prepare_stream(
    config: StreamMLConfig,
    cache_dir: str = "mnist_cache",
) -> List[MNISTRecord]:
    """End-to-end convenience: load MNIST and build stream records.

    Parameters
    ----------
    config    : StreamMLConfig.
    cache_dir : Passed through to load_mnist.

    Returns
    -------
    Ordered list of MNISTRecord ready to hand to env.from_collection().
    """
    X, y = load_mnist(cache_dir=cache_dir)
    return build_stream_records(X, y, config)
