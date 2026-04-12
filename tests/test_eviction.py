import pytest
import numpy as np

from src.eviction.fifo import FIFOEviction
from src.eviction.reservoir import ReservoirEviction


# ------------------------
# FIFO TESTS
# ------------------------

def test_fifo_not_full():
    fifo = FIFOEviction()
    buffer = [1, 2]

    result = fifo.apply(buffer, 3, max_size=5)

    assert result == [1, 2, 3]


def test_fifo_when_full():
    fifo = FIFOEviction()
    buffer = [1, 2, 3]

    result = fifo.apply(buffer, 4, max_size=3)

    # oldest (1) should be removed
    assert result == [2, 3, 4]


def test_fifo_multiple_insertions():
    fifo = FIFOEviction()
    buffer = []

    max_size = 3

    buffer = fifo.apply(buffer, 1, max_size)
    buffer = fifo.apply(buffer, 2, max_size)
    buffer = fifo.apply(buffer, 3, max_size)
    buffer = fifo.apply(buffer, 4, max_size)

    assert buffer == [2, 3, 4]


# ------------------------
# RESERVOIR TESTS
# ------------------------

def test_reservoir_not_full():
    reservoir = ReservoirEviction()
    buffer = [1, 2]

    result = reservoir.apply(buffer, 3, max_size=5)

    assert result == [1, 2, 3]


def test_reservoir_size_never_exceeds():
    reservoir = ReservoirEviction()
    buffer = []

    max_size = 5

    for i in range(100):
        buffer = reservoir.apply(buffer, i, max_size)

    assert len(buffer) == max_size


def test_reservoir_replacement(monkeypatch):
    """
    Force deterministic behavior by mocking np.random.randint
    """
    reservoir = ReservoirEviction()
    buffer = [10, 20, 30]

    # always replace index 1
    monkeypatch.setattr(np.random, "randint", lambda low, high: 1)

    result = reservoir.apply(buffer, 99, max_size=3)

    assert result == [10, 99, 30]


def test_reservoir_multiple_replacements(monkeypatch):
    reservoir = ReservoirEviction()
    buffer = [1, 2, 3]

    # cycle replacements at index 0
    monkeypatch.setattr(np.random, "randint", lambda low, high: 0)

    buffer = reservoir.apply(buffer, 10, max_size=3)
    buffer = reservoir.apply(buffer, 20, max_size=3)

    assert buffer[0] == 20
    assert len(buffer) == 3