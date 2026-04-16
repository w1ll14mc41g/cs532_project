from sklearn.linear_model import SGDClassifier
from pyflink.datastream.functions import KeyedBroadcastProcessFunction
from pyflink.common import Types
from pyflink.datastream.state import (
    ListStateDescriptor,
    ValueStateDescriptor,
    MapStateDescriptor
)
from src.data.mnist_stream import ModelUpdate
from src.eviction.fifo import FIFOEviction
from src.eviction.reservoir import ReservoirEviction
import numpy as np
import pickle
import time


class TrainingFunction(KeyedBroadcastProcessFunction):

    def __init__(self, buffer_size=50, timer_interval_ms=3000, eviction_policy="fifo"):
        self.max_buffer_size = buffer_size
        self.timer_interval = timer_interval_ms
        self.eviction_policy = eviction_policy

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
        print(f"[Broadcast] Received weights version={value.version}", flush=True)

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
            model = SGDClassifier()
            step = 0
        else:
            model = pickle.loads(serialized_model)
            step = self.step_state.value() or 0

        try:
            if step == 0:
                model.partial_fit(X, y, classes=np.arange(10))
            else:
                model.partial_fit(X, y)

            self.model_state.update(pickle.dumps(model))
            step = step + len(X)
            
            print(f"[Training] Step {step} -> trained on {len(X)} samples", flush=True)

            
            try:
                broadcast_state = ctx.get_broadcast_state(self.weights_desc)
                latest_weights = broadcast_state.get("latest")
                if latest_weights:
                    print(f"[Training] Using broadcast weights v{latest_weights.version}", flush=True)
            except Exception as e:
                print(f"[Broadcast ERROR] {e}", flush=True)

            self.buffer_state.clear()

            yield ModelUpdate(
                model_bytes=pickle.dumps(model),
                step=step,
                accuracy=0.0,
                timestamp_ms=time.time() * 1000
            )

        except Exception as e:
            print(f"[Training ERROR] {e}", flush=True)
            raise

        self.timer_state.clear()
        self._register_next_timer(ctx)

    def _register_next_timer(self, ctx):
        next_trigger = ctx.timer_service().current_processing_time() + self.timer_interval
        ctx.timer_service().register_processing_time_timer(next_trigger)
        self.timer_state.update(next_trigger)

   