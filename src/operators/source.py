"""
Flink source operator: MNIST stream with optional rate limiting.

PyFlink's current Python API does not support the old pattern of subclassing
``SourceFunction`` directly and passing that Python object to ``env.add_source``.
To keep the pipeline compatible across PyFlink versions, this module builds the
source from ``env.from_collection(records)`` and applies an optional throttling
map step when ``emission_rate_ms > 0``.
"""

from __future__ import annotations

import time
from typing import List

from pyflink.common.typeinfo import Types
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.functions import MapFunction

from src.config import StreamMLConfig
from src.data.mnist_stream import MNISTRecord


class MNISTSourceFunction:
    """Compatibility container for the legacy source-construction API.

    Tests and older call sites still instantiate this class directly, but the
    actual Flink stream is constructed by ``build_source_stream`` below.
    """

    def __init__(self, records: List[MNISTRecord], emission_rate_ms: int = 0) -> None:
        self.records = records
        self.emission_rate_ms = emission_rate_ms


class _RateLimitMap(MapFunction):
    """Throttle record emission without relying on a custom Python source."""

    def __init__(self, emission_rate_ms: int) -> None:
        super().__init__()
        self._sleep_s = emission_rate_ms / 1000.0

    def map(self, record: MNISTRecord) -> MNISTRecord:
        if self._sleep_s > 0:
            time.sleep(self._sleep_s)
        return record


# --------------------------------------------------------------------------- #
# Convenience builder                                                          #
# --------------------------------------------------------------------------- #

def build_source_stream(
    env: StreamExecutionEnvironment,
    records: List[MNISTRecord],
    config: StreamMLConfig,
):
    """Register the MNIST source with the Flink execution environment.

    Build the source stream from a Python collection, with an optional
    rate-limiting map step for local experiments.
    """
    stream = env.from_collection(records)
    if config.emission_rate_ms > 0:
        stream = stream.map(
            _RateLimitMap(config.emission_rate_ms),
            output_type=Types.PICKLED_BYTE_ARRAY(),
        )
    return stream
