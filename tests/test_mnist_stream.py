"""
Unit tests for the MNIST source and concept-drift simulation.

Owner: Nibedita Biswal

These tests use synthetic data so they do NOT download MNIST or require a
network connection. They exercise ``build_stream_records`` directly with a
small handcrafted (X, y) pair.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import StreamMLConfig
from src.data.mnist_stream import (
    MNISTRecord,
    build_stream_records,
)


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #

@pytest.fixture
def synthetic_mnist():
    """A tiny synthetic stand-in for MNIST: 200 samples of 4-d features.

    20 examples per class (0..9). Using fewer than 784 features keeps the
    tests fast while preserving every code path in build_stream_records.
    """
    rng = np.random.default_rng(0)
    per_class = 20
    n = per_class * 10
    X = rng.standard_normal(size=(n, 4), dtype=np.float32)
    y = np.concatenate([np.full(per_class, c, dtype=np.int32) for c in range(10)])
    perm = rng.permutation(n)
    return X[perm], y[perm]


@pytest.fixture
def small_config() -> StreamMLConfig:
    """A 20-record stream with drift exactly at the midpoint."""
    return StreamMLConfig(
        max_records=20,
        drift_fraction=0.5,
        pre_drift_classes=(0, 1, 2, 3, 4),
        post_drift_classes=(5, 6, 7, 8, 9),
        random_seed=42,
    )


# --------------------------------------------------------------------------- #
# Basic shape / contract tests                                                 #
# --------------------------------------------------------------------------- #

def test_build_stream_records_length(synthetic_mnist, small_config):
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    assert len(records) == small_config.max_records


def test_records_are_MNISTRecord_instances(synthetic_mnist, small_config):
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    assert all(isinstance(r, MNISTRecord) for r in records)


def test_idx_field_increments_globally(synthetic_mnist, small_config):
    """idx must equal the global position in the stream."""
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    for expected, r in enumerate(records):
        assert r.idx == expected


def test_feature_shape_preserved(synthetic_mnist, small_config):
    """Each record's features vector must match the input feature dim."""
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    for r in records:
        assert r.features.shape == (X.shape[1],)


# --------------------------------------------------------------------------- #
# Concept-drift tests                                                          #
# --------------------------------------------------------------------------- #

def test_drift_point_is_expected_value(small_config):
    # drift_fraction=0.5, max_records=20 -> drift_point=10
    assert small_config.drift_point == 10


def test_pre_drift_labels_are_in_pre_drift_classes(synthetic_mnist, small_config):
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    pre = records[: small_config.drift_point]
    for r in pre:
        assert r.true_label in small_config.pre_drift_classes, (
            f"pre-drift record {r.idx} had label {r.true_label} "
            f"not in {small_config.pre_drift_classes}"
        )
        assert r.is_drift_phase is False


def test_post_drift_labels_are_in_post_drift_classes(synthetic_mnist, small_config):
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    post = records[small_config.drift_point:]
    for r in post:
        assert r.true_label in small_config.post_drift_classes, (
            f"post-drift record {r.idx} had label {r.true_label} "
            f"not in {small_config.post_drift_classes}"
        )
        assert r.is_drift_phase is True


def test_is_drift_phase_flips_at_drift_point(synthetic_mnist, small_config):
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    boundary = next(r.idx for r in records if r.is_drift_phase)
    assert boundary == small_config.drift_point


# --------------------------------------------------------------------------- #
# Reproducibility                                                              #
# --------------------------------------------------------------------------- #

def test_same_seed_produces_same_stream(synthetic_mnist):
    """Two runs with the same random_seed must produce identical label order."""
    X, y = synthetic_mnist
    cfg = StreamMLConfig(max_records=20, random_seed=123)
    a = [r.true_label for r in build_stream_records(X, y, cfg)]
    b = [r.true_label for r in build_stream_records(X, y, cfg)]
    assert a == b


def test_different_seeds_produce_different_streams(synthetic_mnist):
    X, y = synthetic_mnist
    a = [r.true_label for r in build_stream_records(
        X, y, StreamMLConfig(max_records=20, random_seed=1))]
    b = [r.true_label for r in build_stream_records(
        X, y, StreamMLConfig(max_records=20, random_seed=2))]
    assert a != b


# --------------------------------------------------------------------------- #
# Config / drift_fraction edge cases                                           #
# --------------------------------------------------------------------------- #

def test_drift_at_start(synthetic_mnist):
    """drift_fraction=0.0 -> entire stream is post-drift."""
    X, y = synthetic_mnist
    cfg = StreamMLConfig(max_records=10, drift_fraction=0.0, random_seed=0)
    records = build_stream_records(X, y, cfg)
    assert all(r.is_drift_phase for r in records)


def test_drift_at_end(synthetic_mnist):
    """drift_fraction=1.0 -> entire stream is pre-drift."""
    X, y = synthetic_mnist
    cfg = StreamMLConfig(max_records=10, drift_fraction=1.0, random_seed=0)
    records = build_stream_records(X, y, cfg)
    assert all(not r.is_drift_phase for r in records)


# --------------------------------------------------------------------------- #
# Source function smoke test (does not run Flink, just constructs the object) #
# --------------------------------------------------------------------------- #

def test_mnist_source_function_constructs(synthetic_mnist, small_config):
    """Ensure MNISTSourceFunction can wrap the built records without error.

    Skipped when pyflink is not installed (e.g. CI sandbox).
    """
    pytest.importorskip(
        "pyflink.datastream",
        reason="pyflink not installed — skipping source-operator construction test.",
    )
    from src.operators.source import MNISTSourceFunction
    X, y = synthetic_mnist
    records = build_stream_records(X, y, small_config)
    src = MNISTSourceFunction(records, emission_rate_ms=0)
    assert src is not None
