from sklearn.linear_model import SGDClassifier
from pyflink.datastream.functions import KeyedProcessFunction
from pyflink.common import Types
from pyflink.datastream.state import (
    ListStateDescriptor,
    ValueStateDescriptor,
)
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


class TrainingFunction(KeyedProcessFunction):
    

    def __init__(self, config, buffer_size=500, timer_interval_ms=5000, eviction_policy="fifo"):
        self.config = config
        self.max_buffer_size = buffer_size
        self.timer_interval = timer_interval_ms
        self.eviction_policy = eviction_policy
        self._mlflow_logger = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self, runtime_context):
        # Eviction policy
        if self.eviction_policy == "fifo":
            self.eviction = FIFOEviction()
        else:
            self.eviction = ReservoirEviction()

        # Flink state descriptors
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

        
        try:
            self._mlflow_logger = MLflowLogger(
                self.config,
                experiment_name=self.config.mlflow_experiment_name,
            )
            self._mlflow_logger.start_run(run_name=self.config.mlflow_run_name)
        except Exception as e:
            print(f"[MLflow INIT ERROR] {e}", flush=True)
            self._mlflow_logger = None

    def close(self):
        if self._mlflow_logger is not None:
            try:
                self._mlflow_logger.end_run()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Main stream: labeled samples gelen taraf
    # ------------------------------------------------------------------

    def process_element(self, value, ctx):
        
        current = self.buffer_state.get()
        buffer = list(current) if current is not None else []

        buffer = self.eviction.apply(buffer, value, self.max_buffer_size)
        self.buffer_state.update(buffer)

        
        current_timer = self.timer_state.value()
        if current_timer is None:
            trigger_time = (
                ctx.timer_service().current_processing_time() + self.timer_interval
            )
            ctx.timer_service().register_processing_time_timer(trigger_time)
            self.timer_state.update(trigger_time)

    # ------------------------------------------------------------------
    # Timer callback: partial_fit + MLflow log + ModelUpdate yield
    # ------------------------------------------------------------------

    def on_timer(self, timestamp, ctx):
        print("[DEBUG] TIMER FIRED", flush=True)

        # Timer state'i temizle — bir sonraki timer process_element'te kurulacak
        self.timer_state.clear()

        current_buffer = self.buffer_state.get()
        buffer = list(current_buffer) if current_buffer is not None else []

        if len(buffer) < 2:
            # Yeterli veri yok; timer'ı yeniden kur ve çık
            self._register_next_timer(ctx)
            return

        
        deserialized = [
            pickle.loads(d) if isinstance(d, (bytes, bytearray)) else d
            for d in buffer
        ]
        X = np.array([d.features for d in deserialized])
        y = np.array([d.true_label for d in deserialized])

        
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
                model.partial_fit(X, y, classes=np.arange(self.config.n_classes))
            else:
                model.partial_fit(X, y)

            
            accuracy = float(model.score(X, y))

            
            step = step + len(X)
            self.step_state.update(step)

            
            self.model_state.update(pickle.dumps(model))

            training_duration_ms = (time.time() - train_start) * 1000.0

            print(
                f"[Training] Step {step} → {len(X)} sample, "
                f"accuracy={accuracy:.4f}, duration={training_duration_ms:.1f}ms",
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
                    
                    self._mlflow_logger.log_memory_usage(step=step)
                except Exception as e:
                    print(f"[MLflow LOG ERROR] {e}", flush=True)

            
            self.buffer_state.clear()

            
            yield ModelUpdate(
                model_bytes=pickle.dumps(model),
                step=step,
                accuracy=accuracy,
                timestamp_ms=time.time() * 1000,
            )

        except Exception as e:
            print(f"[Training ERROR] {e}", flush=True)
            # raise öncesi timer'ı kur; yoksa pipeline durur
            self._register_next_timer(ctx)
            raise

        
        self._register_next_timer(ctx)

    # ------------------------------------------------------------------
    # Timer helper
    # ------------------------------------------------------------------

    def _register_next_timer(self, ctx):
        next_trigger = (
            ctx.timer_service().current_processing_time() + self.timer_interval
        )
        ctx.timer_service().register_processing_time_timer(next_trigger)
        self.timer_state.update(next_trigger)