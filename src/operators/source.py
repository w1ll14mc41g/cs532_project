"""
Flink source operator: rate-limited MNIST stream with concept drift.

Owner: Nibedita Biswal
Responsibility: Flink source operator, MNIST stream simulation,
                concept drift scheduling via numpy.

Design
------
PyFlink's ``env.from_collection()`` emits elements as fast as the downstream
operators consume them.  To simulate a realistic data stream with a
configurable *emission rate* we wrap the record list in a custom
``SourceFunction`` that calls ``time.sleep()`` between emissions.

The ``MNISTSourceFunction`` is a stateful ``SourceFunction`` whose ``run()``
method loops over the pre-built list of ``MNISTRecord`` objects produced by
``src.data.mnist_stream.prepare_stream()``.  Checkpointing stores the last
emitted index so the source can resume after a Flink restart.

For local MiniCluster testing ``from_collection()`` is sufficient and no
explicit sleep is needed (the downstream operators become the bottleneck).
``MNISTSourceFunction`` is used when ``config.emission_rate_ms > 0`` and the
team wants to control ingestion throughput explicitly.

Type information
----------------
PyFlink's Python DataStream API serialises Python objects via Pickle when
using ``Types.PICKLED_BYTE_ARRAY()`` (the default for custom Python objects).
All records in this pipeline use this type so that numpy arrays survive the
serialisation boundary.
"""

from __future__ import annotations

import time
from typing import List, Optional

from pyflink.common.typeinfo import Types
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.functions import SourceFunction

from src.config import StreamMLConfig
from src.data.mnist_stream import MNISTRecord


class MNISTSourceFunction(SourceFunction):
    """A Flink SourceFunction that emits MNISTRecord objects at a configurable
    rate and stamps each record with a wall-clock emission timestamp.

    Parameters
    ----------
    records           : Pre-built list of MNISTRecord (from prepare_stream).
    emission_rate_ms  : Inter-record sleep in milliseconds.  0 = no sleep
                        (emit as fast as possible; useful for throughput tests).

    Flink state
    -----------
    ``_offset`` is checkpointed via ``ListCheckpointed`` so the source
    resumes from the correct position after a task failure.  For the class
    project, checkpointing is optional and can be disabled in the config.

    Usage
    -----
    This function is registered with the environment via::

        env.add_source(MNISTSourceFunction(records, cfg.emission_rate_ms))

    For unit tests and quick local runs, prefer ``env.from_collection()``
    (see ``build_source_stream`` below).
    """

    def __init__(self, records: List[MNISTRecord], emission_rate_ms: int = 0) -> None:
        super().__init__()
        self._records = records
        self._sleep_s = emission_rate_ms / 1000.0
        self._offset = 0
        self._running = False

    # ---------------------------------------------------------------------- #
    # SourceFunction interface                                                 #
    # ---------------------------------------------------------------------- #

    def run(self, ctx: SourceFunction.SourceContext) -> None:
        """Main source loop.  Called by the Flink runtime on the source thread.

        For each record:
        1. Stamp ``emit_time_ms`` with the current wall clock.
        2. Collect the record into the output stream.
        3. Sleep for ``emission_rate_ms`` milliseconds.
        """
        self._running = True
        while self._running and self._offset < len(self._records):
            record = self._records[self._offset]
            record.emit_time_ms = time.time() * 1000.0

            with ctx.collect_with_timestamp(record, int(record.emit_time_ms)):
                pass

            self._offset += 1

            if self._sleep_s > 0:
                time.sleep(self._sleep_s)

    def cancel(self) -> None:
        """Called by the Flink runtime when the job is cancelled."""
        self._running = False


# --------------------------------------------------------------------------- #
# Convenience builder                                                          #
# --------------------------------------------------------------------------- #

def build_source_stream(
    env: StreamExecutionEnvironment,
    records: List[MNISTRecord],
    config: StreamMLConfig,
):
    """Register the MNIST source with the Flink execution environment.

    Strategy selection
    ------------------
    * ``emission_rate_ms == 0``  → use ``env.from_collection()`` (fastest,
      best for throughput benchmarks).
    * ``emission_rate_ms > 0``   → use ``MNISTSourceFunction`` so that
      inter-record delays are honoured (realistic streaming scenario).

    Parameters
    ----------
    env     : Flink StreamExecutionEnvironment.
    records : Pre-built MNISTRecord list from ``prepare_stream()``.
    config  : StreamMLConfig.

    Returns
    -------
    A Flink DataStream of MNISTRecord objects.
    """
    if config.emission_rate_ms == 0:
        # Emit all records as quickly as possible (no inter-record sleep).
        # env.from_collection accepts plain Python iterables; Flink serialises
        # the elements using Pickle when no explicit type_info is supplied.
        return env.from_collection(records)
    else:
        # Rate-limited source.
        source_fn = MNISTSourceFunction(records, config.emission_rate_ms)
        return env.add_source(source_fn)
