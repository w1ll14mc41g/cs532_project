from src.config import StreamMLConfig
from src.data.mnist_stream import ModelUpdate
from src.operators.training import TrainingFunction
from src.pipeline import _PollModelRelay
import src.model_relay as relay


def setup_function():
    relay.clear()


def teardown_function():
    relay.clear()


def _make_update(step: int) -> ModelUpdate:
    return ModelUpdate(
        model_bytes=f"model-{step}".encode(),
        step=step,
        accuracy=0.5 + (step / 100.0),
        timestamp_ms=float(step),
    )


def test_put_and_get_round_trip():
    update = _make_update(1)

    relay.put(update)

    assert relay.get(timeout=0.1) == update


def test_clear_drains_queue_and_resets_shutdown():
    relay.put(_make_update(1))
    relay.signal_shutdown()

    relay.clear()

    assert relay.get(timeout=0.05) is None
    assert not relay.is_shutdown()


def test_poll_model_relay_drains_all_pending_updates():
    updates = [_make_update(1), _make_update(2)]
    for update in updates:
        relay.put(update)
    relay.signal_shutdown()

    poller = _PollModelRelay()
    collected = list(poller.flat_map(0))

    assert collected == updates


def test_training_close_signals_relay_shutdown():
    fn = TrainingFunction(StreamMLConfig())
    fn._mlflow_logger = None

    fn.close()

    assert relay.is_shutdown()
