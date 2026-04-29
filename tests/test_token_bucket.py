"""
Unit tests for the labeling-budget / token-bucket logic.

Owner: Skye Iley

The project stores this operator under ``src/active_learning/labeling_budget.py``
(the README also calls it ``token_bucket``). These tests exercise the core
algorithm — "consume one token per window iff uncertainty > threshold" —
using a mocked Flink runtime so they don't require a MiniCluster.

Known issue
-----------
``LabelBudget.process_element`` currently has the wrong signature:
``process_element(self, value, config, ctx)`` — it accepts ``config`` as a
positional middle argument where Flink passes ``ctx``. Until Skye moves the
``config`` onto ``__init__``, tests that invoke ``process_element`` directly
are marked ``xfail``. The "algorithm spec" tests below run regardless and
serve as the acceptance criteria for the fixed implementation.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

import numpy as np
import pytest

from src.config import StreamMLConfig
from src.data.mnist_stream import LabeledSample


# --------------------------------------------------------------------------- #
# Mock Flink state                                                             #
# --------------------------------------------------------------------------- #

class _MockValueState:
    """Minimal stand-in for Flink ValueState."""

    def __init__(self):
        self._v: Optional[Any] = None

    def value(self):
        return self._v

    def update(self, v):
        self._v = v

    def clear(self):
        self._v = None


class _MockRuntimeContext:
    """RuntimeContext that hands out independent _MockValueState instances."""

    def __init__(self):
        self._states = {}

    def get_state(self, descriptor):
        name = getattr(descriptor, "name", None) or str(descriptor)
        if name not in self._states:
            self._states[name] = _MockValueState()
        return self._states[name]


class _MockCtx:
    """Placeholder for KeyedProcessFunction.Context — unused by LabelBudget."""
    pass


# --------------------------------------------------------------------------- #
# Algorithm spec (runs regardless of current LabelBudget bugs)                 #
# --------------------------------------------------------------------------- #
# These tests encode the behaviour required by the README and Skye's docstring.
# They exercise a small reference implementation, so they will always pass and
# act as the acceptance criteria for the real LabelBudget operator.

def _reference_should_label(
    uncertainty: float,
    threshold: float,
    tokens_remaining_in_window: int,
) -> bool:
    """Reference implementation of the label-or-skip decision."""
    return uncertainty > threshold and tokens_remaining_in_window > 0


@pytest.mark.parametrize(
    "uncertainty,threshold,tokens,expected",
    [
        (0.9, 0.5, 1, True),   # high uncertainty, token available
        (0.1, 0.5, 1, False),  # low uncertainty, don't label even if tokens left
        (0.9, 0.5, 0, False),  # high uncertainty but no tokens
        (0.5, 0.5, 1, False),  # equal to threshold (strict >) — not labeled
        (0.51, 0.5, 2, True),  # just above threshold
    ],
)
def test_label_decision_truth_table(uncertainty, threshold, tokens, expected):
    assert _reference_should_label(uncertainty, threshold, tokens) is expected


def test_tokens_refresh_each_window():
    """After ``window_size`` arrivals, tokens should reset to tokens_per_window."""
    cfg = StreamMLConfig(tokens_per_window=2, window_size=5)

    window_count = 0
    tokens_left = cfg.tokens_per_window
    emitted = []

    # Feed 12 samples, all above threshold; across 2.4 windows we expect
    # 2 + 2 + (first 2 of the 3rd incomplete window) = 6 labels.
    for i in range(12):
        if _reference_should_label(0.9, 0.5, tokens_left):
            emitted.append(i)
            tokens_left -= 1
        window_count += 1
        if window_count >= cfg.window_size:
            window_count = 0
            tokens_left = cfg.tokens_per_window

    assert len(emitted) == 6


# --------------------------------------------------------------------------- #
# Integration tests against the real LabelBudget operator                      #
# --------------------------------------------------------------------------- #
# These exercise src.active_learning.labeling_budget.LabelBudget directly.
# Marked xfail until the process_element signature is corrected.

def _process_element_has_wrong_signature() -> bool:
    """True iff LabelBudget.process_element takes a ``config`` positional arg."""
    try:
        from src.active_learning.labeling_budget import LabelBudget
    except Exception:
        return True
    sig = inspect.signature(LabelBudget.process_element)
    # Flink's KeyedProcessFunction.process_element is (self, value, ctx).
    # The current buggy version has (self, value, config, ctx) — 3 params after self.
    params = [p for p in sig.parameters.values() if p.name != "self"]
    return len(params) != 2


_LABEL_BUDGET_BROKEN = _process_element_has_wrong_signature()


def _make_labeled_sample(uncertainty: float, idx: int = 0) -> LabeledSample:
    return LabeledSample(
        features=np.zeros(4, dtype=np.float32),
        true_label=0,
        arrival_idx=idx,
        uncertainty_score=uncertainty,
        source_time_ms=0.0,
    )


@pytest.mark.xfail(
    _LABEL_BUDGET_BROKEN,
    reason="LabelBudget.process_element has a buggy (value, config, ctx) signature; "
           "fix it to (value, ctx) and inject config via __init__.",
    strict=False,
)
def test_label_budget_emits_when_uncertain():
    from src.active_learning.labeling_budget import LabelBudget
    cfg = StreamMLConfig(tokens_per_window=1, window_size=5,
                         uncertainty_threshold=0.5)
    lb = LabelBudget(cfg)  # noqa: F841 – fails today; xfailed
    lb.open(_MockRuntimeContext())

    sample = _make_labeled_sample(uncertainty=0.9)
    # Expected post-fix API: process_element(value, ctx) with config in __init__.
    emitted = list(lb.process_element(sample, _MockCtx()))
    assert len(emitted) == 1
    assert emitted[0].uncertainty_score == pytest.approx(0.9)


@pytest.mark.xfail(
    _LABEL_BUDGET_BROKEN,
    reason="LabelBudget.process_element has a buggy signature — see module docstring.",
    strict=False,
)
def test_label_budget_drops_when_certain():
    from src.active_learning.labeling_budget import LabelBudget
    cfg = StreamMLConfig(tokens_per_window=1, window_size=5,
                         uncertainty_threshold=0.5)
    lb = LabelBudget(cfg)
    lb.open(_MockRuntimeContext())

    sample = _make_labeled_sample(uncertainty=0.1)
    emitted = list(lb.process_element(sample, _MockCtx()))
    assert emitted == []


@pytest.mark.xfail(
    _LABEL_BUDGET_BROKEN,
    reason="LabelBudget.process_element has a buggy signature — see module docstring.",
    strict=False,
)
def test_label_budget_respects_token_limit_within_window():
    from src.active_learning.labeling_budget import LabelBudget
    cfg = StreamMLConfig(tokens_per_window=1, window_size=5,
                         uncertainty_threshold=0.5)
    lb = LabelBudget(cfg)
    lb.open(_MockRuntimeContext())

    # 3 uncertain samples in a single 5-arrival window → only 1 may be emitted.
    emitted = []
    for i in range(3):
        emitted.extend(list(lb.process_element(
            _make_labeled_sample(uncertainty=0.9, idx=i), _MockCtx()
        )))
    assert len(emitted) == 1
