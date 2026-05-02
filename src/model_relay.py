"""
Thread-safe relay queue for training -> inference model updates.

Flink's graph is a DAG, so the training operator cannot feed its ModelUpdate
stream directly back into the inference operator. For local parallelism=1 runs
we bridge that gap with an in-process queue:

  TrainingFunction.on_timer() -> model_relay.put(update)
  ModelBroadcastSource.run()  -> model_relay.get(...) -> broadcast stream

This is a local-development workaround, not a fault-tolerant production design.
"""

from __future__ import annotations

import queue
import threading
from typing import Optional

from src.data.mnist_stream import ModelUpdate


_RELAY: "queue.Queue[ModelUpdate]" = queue.Queue()
_SHUTDOWN = threading.Event()


def put(update: ModelUpdate) -> None:
    """Queue a training update for the broadcast relay source."""
    _RELAY.put_nowait(update)


def get(timeout: float = 0.5) -> Optional[ModelUpdate]:
    """Return the next queued update, or None if the timeout elapses."""
    try:
        return _RELAY.get(timeout=timeout)
    except queue.Empty:
        return None


def signal_shutdown() -> None:
    """Mark the relay as complete so the broadcast source can terminate."""
    _SHUTDOWN.set()


def is_shutdown() -> bool:
    """Return True once shutdown has been signaled."""
    return _SHUTDOWN.is_set()


def clear() -> None:
    """Drain queued updates and reset the shutdown flag."""
    _SHUTDOWN.clear()
    while not _RELAY.empty():
        try:
            _RELAY.get_nowait()
        except queue.Empty:
            break
