from sklearn.linear_model import SGDClassifier
from pyflink.datastream.functions import KeyedBroadcastProcessFunction
from pyflink.common import Types
from pyflink.datastream.state import (
    ListStateDescriptor,
    ValueStateDescriptor,
    MapStateDescriptor
)
import src.model_relay as model_relay
from src.data.mnist_stream import ModelUpdate
from src.eviction.fifo import FIFOEviction
from src.eviction.reservoir import ReservoirEviction
from src.metrics.logger import MLflowLogger
import numpy as np
import pickle
import time
try:
    import resource
    _HAS_RESOURCE = True
except ImportError:
    _HAS_RESOURCE = False


class TrainingFunction(KeyedBroadcastProcessFunction):

    def __init__(self, config, buffer_size=50, timer_interval_ms=3000, eviction_policy="fifo"):
        self.config = config
        self.max_buffer_size = buffer_size
        self.timer_interval = timer_interval_ms
        self.eviction_policy = eviction_policy
        self._mlflow_logger = None

    def open(self, runtime_context):

        if self.eviction_policy == "fifo":
            self.eviction = FIFOEviction()
        else:
            self.eviction = ReservoirEviction()

        self.buffer_state = runtime_context.get_list_state(
            ListStateDescriptor("replay_buffer", Types.PICKLED_BYTE_ARRAY())
        )
        self.step_state = runtime_context.get_state(
            ValueStateDescriptor("step", Types.LONG())
        )
        self.model_state = runtime_context.get_state(
            ValueStateDescriptor("model", Types.PICKLED_BYTE_ARRAY())
        )
        self.timer_state = runtime_context.get_state(
            ValueStateDescriptor("next_timer", Types.LONG())
        )
        self.weights_desc = MapStateDescriptor(
            "model_weights",
            Types.STRING(),
            Types.ROW_NAMED(
                ["version", "coeffs"],
                [Types.FLOAT(), Types.BASIC_ARRAY(Types.FLOAT())]
            )
        )

        
        try:
            self._mlflow_logger = MLflowLogger(
                self.config,
                experiment_name=self.config.mlflow_experiment_name
            )
            self._mlflow_logger.start_run(run_name=self.config.mlflow_run_name)
        except Exception as e:
            print(f"[MLflow INIT ERROR] {e}", flush=True)
            self._mlflow_logger = None

    def process_element(self, value, ctx):

        print("[DEBUG] process_element fired", flush=True)

        current = self.buffer_state.get()
        buffer = list(current) if current is not None else []

        buffer = self.eviction.apply(buffer, value, self.max_buffer_size)
        self.buffer_state.update(buffer)

        current_timer = self.timer_state.value()
        if current_timer is None:
            trigger_time = ctx.timer_service().current_processing_time() + self.timer_interval
            ctx.timer_service().register_processing_time_timer(trigger_time)
            self.timer_state.update(trigger_time)

    
    def process_broadcast_element(self, value, ctx):
        broadcast_state = ctx.get_broadcast_state(self.weights_desc)
        broadcast_state.put("latest", value)
        print(f"[Broadcast] Stored weights version={value.version}", flush=True)

    def on_timer(self, timestamp, ctx):
        print("[DEBUG] TIMER FIRED", flush=True)

        current_buffer = self.buffer_state.get()
        if current_buffer is None:
            self._register_next_timer(ctx)
            return

        buffer = list(current_buffer)
        if len(buffer) < 2:
            self._register_next_timer(ctx)
            return

        deserialized_buffer = [
            pickle.loads(d) if isinstance(d, (bytes, bytearray)) else d
            for d in buffer
        ]
        X = np.array([d.features for d in deserialized_buffer])
        y = np.array([d.true_label for d in deserialized_buffer])

        serialized_model = self.model_state.value()
        if serialized_model is None:
            model = SGDClassifier(
                loss=self.config.sgd_loss,
                learning_rate=self.config.sgd_learning_rate,
                alpha=self.config.sgd_alpha,
                random_state=self.config.random_seed,
            )
            step = 0
        else:
            model = pickle.loads(serialized_model)
            step = self.step_state.value() or 0

        train_start = time.time()
        try:
            if step == 0:
                model.partial_fit(X, y, classes=np.arange(10))
            else:
                model.partial_fit(X, y)

            # FIX #3 — hardcoded 0.0 yerine gerçek accuracy
            accuracy = float(model.score(X, y))

            self.model_state.update(pickle.dumps(model))

            # FIX #1 — step_state güncellenmiyordu, şimdi eklendi
            step = step + len(X)
            self.step_state.update(step)

            training_duration_ms = (time.time() - train_start) * 1000.0

            print(
                f"[Training] Step {step} -> trained on {len(X)} samples, "
                f"accuracy={accuracy:.4f}",
                flush=True,
            )

            
            if self._mlflow_logger is not None:
                try:
                    self._mlflow_logger.log_training_metrics(
                        step=step,
                        accuracy=accuracy,
                        buffer_size=len(buffer),
                        labels_consumed=len(buffer),
                        training_duration_ms=training_duration_ms,
                    )
                    
                    try:
                        if _HAS_RESOURCE:
                            import resource as _resource
                            memory_mb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024.0
                        else:
                            import psutil, os
                            memory_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)

                        import mlflow
                        mlflow.log_metric("memory_mb", memory_mb, step=step)

                    except Exception:
                        pass
                except Exception as e:
                    print(f"[MLflow LOG ERROR] {e}", flush=True)

            self.buffer_state.clear()

            update = ModelUpdate(
                model_bytes=pickle.dumps(model),
                step=step,
                accuracy=accuracy,          # FIX #3
                timestamp_ms=time.time() * 1000,
            )
            model_relay.put(update)
            yield update

        except Exception as e:
            print(f"[Training ERROR] {e}", flush=True)
            raise

        self.timer_state.clear()
        self._register_next_timer(ctx)

    def _register_next_timer(self, ctx):
        next_trigger = ctx.timer_service().current_processing_time() + self.timer_interval
        ctx.timer_service().register_processing_time_timer(next_trigger)
        self.timer_state.update(next_trigger)

    def close(self):
        """Operator kapanırken MLflow run'ı temiz kapat."""
        model_relay.signal_shutdown()
        if self._mlflow_logger is not None:
            try:
                self._mlflow_logger.end_run()
            except Exception:
                pass
