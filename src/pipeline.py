"""
Main Flink job: wires source, inference, and training operators together.

Owner: Nibedita Biswal (team-level glue)

Architecture
------------
    [1] Source Operator (Nibedita)
            MNIST stream with concept drift
                    │
                    ▼
    [2] Inference & Labeling Operator (William / Skye)  ◄── BroadcastStream ──┐
            KeyedBroadcastProcessFunction                                      │
              • main output  → InferencePrediction → sink                     │
              • side output  → LabeledSample (pickled)                        │
                    │                                                          │
                    ▼                                                          │
    [3] Training Operator (Batuhan)                                            │
            KeyedBroadcastProcessFunction                                      │
              • ListState replay buffer + eviction policy                     │
              • ProcessingTimeTimer → partial_fit                             │
              • output: ModelUpdate ──► (future: model_relay → broadcast) ────┘

Cycle-breaking note
-------------------
Flink DAGs cannot express true cycles, so the inference operator's broadcast
input is seeded with a single bootstrap ``ModelUpdate(model_bytes=None, ...)``
and inference falls back to a locally-initialised SGDClassifier until the
training operator publishes real weights.  A proper feedback loop (training →
broadcast → inference) can be added later via a thread-safe relay queue
(see ``stream-ml-master/src/model_relay.py`` for the reference pattern).
This is a TODO for Batuhan / team once training.py is finalised.
"""

from __future__ import annotations

import time
from typing import List, Optional

from pyflink.common import Row
from pyflink.common.typeinfo import Types
from pyflink.datastream import StreamExecutionEnvironment, OutputTag
from pyflink.datastream.functions import MapFunction
from pyflink.datastream.state import MapStateDescriptor

from src.config import StreamMLConfig
from src.data.mnist_stream import (
    MNISTRecord,
    ModelUpdate,
    prepare_stream,
)
from src.operators.source import build_source_stream
from src.operators.inference import InferenceLabelingFunction
from src.operators.training import TrainingFunction


# --------------------------------------------------------------------------- #
# Shared descriptors and tags (must match what the operators use internally)   #
# --------------------------------------------------------------------------- #

# Side-output tag matching InferenceLabelingFunction's labeled_samples tag.
# Flink matches side-output tags by id string, so this must stay in sync.
LABELED_OUTPUT_TAG = OutputTag(
    "labeled_samples",
    Types.PICKLED_BYTE_ARRAY(),
)

# Broadcast descriptor for the inference operator.
# Must match InferenceLabelingFunction._model_state_desc inside open().
MODEL_STATE_DESCRIPTOR = MapStateDescriptor(
    "model_state",
    Types.STRING(),
    Types.PICKLED_BYTE_ARRAY(),
)

# Broadcast descriptor for the training operator.
# Must match TrainingFunction.weights_desc inside open().
WEIGHTS_DESCRIPTOR = MapStateDescriptor(
    "model_weights",
    Types.STRING(),
    Types.ROW_NAMED(
        ["version", "coeffs"],
        [Types.FLOAT(), Types.BASIC_ARRAY(Types.FLOAT())],
    ),
)


# --------------------------------------------------------------------------- #
# Helper map functions                                                         #
# --------------------------------------------------------------------------- #

class _StampEmitTime(MapFunction):
    """Stamp each MNISTRecord with the current wall-clock time (ms).

    Records produced by ``from_collection()`` carry ``emit_time_ms=0.0``
    because they are instantiated before the job starts. This map overwrites
    the field with the actual processing-time wall clock so end-to-end
    latency computed downstream is accurate.
    """

    def map(self, record: MNISTRecord) -> MNISTRecord:
        record.emit_time_ms = time.time() * 1000.0
        return record


class _BootstrapModelUpdate(MapFunction):
    """Convert a sentinel int into a null ModelUpdate.

    Used to seed the inference operator's broadcast state so it has something
    to read before real training output arrives.
    """

    def map(self, value):
        return ModelUpdate(
            model_bytes=None,
            step=0,
            accuracy=0.0,
            timestamp_ms=time.time() * 1000.0,
        )


class InferenceSink(MapFunction):
    """Stateless sink that tracks running accuracy and throughput.

    In production this would write to Kafka / a database. For local runs it
    prints a progress line every 1 000 predictions.
    """

    def __init__(self) -> None:
        super().__init__()
        self._count = 0
        self._correct = 0
        self._start_time: Optional[float] = None

    def map(self, value):
        if self._start_time is None:
            self._start_time = time.time()
        self._count += 1
        if value.predicted_label == value.true_label:
            self._correct += 1
        if self._count % 1_000 == 0:
            elapsed = time.time() - self._start_time
            throughput = self._count / elapsed if elapsed > 0 else 0.0
            accuracy = self._correct / self._count
            print(
                f"[sink] records={self._count:,}  "
                f"accuracy={accuracy:.3f}  "
                f"throughput={throughput:.0f} rec/s",
                flush=True,
            )
        return value


# --------------------------------------------------------------------------- #
# Pipeline builder                                                             #
# --------------------------------------------------------------------------- #

def build_pipeline(
    env: StreamExecutionEnvironment,
    config: StreamMLConfig,
    records: Optional[List[MNISTRecord]] = None,
    cache_dir: str = "mnist_cache",
):
    """Assemble the complete Flink job graph.

    Parameters
    ----------
    env       : Flink StreamExecutionEnvironment (local MiniCluster or remote).
    config    : StreamMLConfig with all tuneable parameters.
    records   : Pre-built MNISTRecord list. If None, ``prepare_stream()`` is
                called automatically (downloads MNIST on first run).
    cache_dir : Directory for caching the downloaded MNIST dataset.

    Returns
    -------
    The inference prediction DataStream (useful for integration tests).
    """
    # ------------------------------------------------------------------ #
    # [0] Load MNIST records                                               #
    # ------------------------------------------------------------------ #
    if records is None:
        print("[pipeline] Loading MNIST stream records …", flush=True)
        records = prepare_stream(config, cache_dir=cache_dir)
    print(
        f"[pipeline] Stream length: {len(records):,} records  "
        f"(drift at record {config.drift_point:,})",
        flush=True,
    )

    # ------------------------------------------------------------------ #
    # [1] Source operator + emit-time stamping                             #
    # ------------------------------------------------------------------ #
    source_stream = build_source_stream(env, records, config)

    stamped_stream = source_stream.map(
        _StampEmitTime(),
        output_type=Types.PICKLED_BYTE_ARRAY(),
    )

    # Key by a constant so all records land in the same task slot at
    # parallelism=1. This is what enables ValueState in the inference op.
    keyed_source = stamped_stream.key_by(lambda _: 0)

    # ------------------------------------------------------------------ #
    # Bootstrap model broadcast (for the inference operator)              #
    # ------------------------------------------------------------------ #
    # One sentinel int mapped to a null ModelUpdate. Until training
    # publishes weights, inference falls back to its default model.
    bootstrap_model_stream = (
        env.from_collection([0])
           .map(_BootstrapModelUpdate(), output_type=Types.PICKLED_BYTE_ARRAY())
    )
    model_broadcast = bootstrap_model_stream.broadcast(MODEL_STATE_DESCRIPTOR)

    # ------------------------------------------------------------------ #
    # [2] Inference & labeling operator                                    #
    # ------------------------------------------------------------------ #
    # NOTE: pass an INSTANCE, not the class (previous bug: `.process(class)`).
    inference_fn = InferenceLabelingFunction(config)

    inference_result = (
        keyed_source
        .connect(model_broadcast)
        .process(inference_fn, output_type=Types.PICKLED_BYTE_ARRAY())
    )

    # Side output: labeled samples flow to the training operator.
    labeled_stream = inference_result.get_side_output(LABELED_OUTPUT_TAG)

    # ------------------------------------------------------------------ #
    # Training broadcast (seed Row stream – training.py currently reads   #
    # but does not apply these; wiring it in properly is Batuhan's task). #
    # ------------------------------------------------------------------ #
    seed_weights = [Row(version=float(0), coeffs=[0.0])]
    weights_stream = env.from_collection(
        seed_weights,
        type_info=Types.ROW_NAMED(
            ["version", "coeffs"],
            [Types.FLOAT(), Types.BASIC_ARRAY(Types.FLOAT())],
        ),
    )
    weights_broadcast = weights_stream.broadcast(WEIGHTS_DESCRIPTOR)

    # ------------------------------------------------------------------ #
    # [3] Training operator                                                #
    # ------------------------------------------------------------------ #
    training_fn = TrainingFunction(
        buffer_size=config.buffer_size,
        timer_interval_ms=config.training_interval_ms,
        eviction_policy=config.eviction_policy,
    )

    training_stream = (
        labeled_stream
        .key_by(lambda _: 0)        # single partition – mirrors inference keying
        .connect(weights_broadcast)
        .process(training_fn)
    )

    # ------------------------------------------------------------------ #
    # Inference output sink                                                #
    # ------------------------------------------------------------------ #
    inference_result.map(InferenceSink()).print()

    # Training output sink – visible confirmation partial_fit is running.
    training_stream.print()

    return inference_result


# --------------------------------------------------------------------------- #
# Top-level entry point                                                        #
# --------------------------------------------------------------------------- #

def run(
    config: StreamMLConfig,
    records: Optional[List[MNISTRecord]] = None,
    cache_dir: str = "mnist_cache",
) -> None:
    """Create the Flink environment and execute the pipeline."""
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(config.parallelism)

    if config.checkpoint_interval_ms > 0:
        env.enable_checkpointing(config.checkpoint_interval_ms)

    build_pipeline(env, config, records, cache_dir=cache_dir)

    print("[pipeline] Submitting Flink job …", flush=True)
    start = time.time()
    env.execute("stream-ml: Stream-Based Continual Learning")
    elapsed = time.time() - start
    print(f"[pipeline] Job finished in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    # Minimal smoke test – use `python main.py` for the real entry point.
    run(StreamMLConfig())
