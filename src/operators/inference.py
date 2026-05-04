"""
Inference & Labeling Operator (KeyedBroadcastProcessFunction)

This operator handles:
  - Main output: Inference predictions to sink
  - Side output: Labeled samples to training operator
  - Broadcast state: Model updates from training operator
  - Token bucket labeling budget with uncertainty sampling
"""

from __future__ import annotations

import pickle
import time
from typing import Iterable, Optional, List

import numpy as np
from pyflink.datastream import KeyedBroadcastProcessFunction, RuntimeContext, OutputTag
from pyflink.datastream.state import (
    ValueStateDescriptor,
    MapStateDescriptor,
    ListStateDescriptor
)
from pyflink.common.typeinfo import Types
from sklearn.linear_model import SGDClassifier
from modAL.uncertainty import classifier_uncertainty

from src.config import StreamMLConfig
from src.data.mnist_stream import (
    MNISTRecord,
    LabeledSample,
    InferencePrediction,
    ModelUpdate
)


class InferenceLabelingFunction(KeyedBroadcastProcessFunction):
    """
    KeyedBroadcastProcessFunction for inference and active learning.
    
    Key: partition key (int) - sample_idx % parallelism
    Broadcast: ModelUpdate from training operator
    """
    
    def __init__(self, config: StreamMLConfig):
        """
        Args:
            config: StreamMLConfig with all parameters
        """
        self.config = config
        self._labeled_output_tag = None
        self._throughput_last_time = None
        self._throughput_counter = 0
        
    def open(self, runtime_context: RuntimeContext):
        """Initialize state descriptors and side output"""
        
        # Side output for labeled samples (goes to training operator)
        self._labeled_output_tag = OutputTag(
            "labeled_samples",
            Types.PICKLED_BYTE_ARRAY()
        )
        
        # Token bucket counter: remaining labels in current window
        self._token_state_desc = ValueStateDescriptor(
            "token_counter",
            Types.INT()
        )
        
        # Window counter: how many samples processed in current window
        self._window_counter_desc = ValueStateDescriptor(
            "window_counter",
            Types.INT()
        )
        
        # Total processed counter (for throughput tracking)
        self._total_processed_desc = ValueStateDescriptor(
            "total_processed",
            Types.LONG()
        )
        
        # Latency buffer: sliding window of recent latencies
        self._latency_state_desc = ListStateDescriptor(
            "latency_buffer",
            Types.FLOAT()
        )
        
        # Broadcast state for model (shared across all keys)
        self._model_state_desc = MapStateDescriptor(
            "model_state",
            Types.STRING(),
            Types.PICKLED_BYTE_ARRAY()
        )

        self._token_state = runtime_context.get_state(self._token_state_desc)
        self._window_state = runtime_context.get_state(self._window_counter_desc)
        self._total_state = runtime_context.get_state(self._total_processed_desc)
        self._latency_state = runtime_context.get_list_state(self._latency_state_desc)
        
    def process_element(
        self,
        value: MNISTRecord,
        ctx: KeyedBroadcastProcessFunction.Context
    ) -> Iterable[InferencePrediction]:
        """
        Process each MNIST record: run inference and decide whether to label
        """
        # Start timing for latency measurement
        inference_start_ms = time.time() * 1000
        
        # ----------------------------
        # 1. Get or initialize state
        # ----------------------------
        token_state = self._token_state
        window_state = self._window_state
        total_state = self._total_state
        
        curr_tokens = token_state.value()
        if curr_tokens is None:
            curr_tokens = self.config.tokens_per_window
            token_state.update(curr_tokens)
            
        curr_window_count = window_state.value()
        if curr_window_count is None:
            curr_window_count = 0
            
        curr_total = total_state.value()
        if curr_total is None:
            curr_total = 0
        
        # Update counters
        curr_window_count += 1
        curr_total += 1
        window_state.update(curr_window_count)
        total_state.update(curr_total)
        
        # Check if need to reset window (replenish tokens)
        if curr_window_count > self.config.window_size:
            curr_window_count = 1
            curr_tokens = self.config.tokens_per_window
            window_state.update(curr_window_count)
            token_state.update(curr_tokens)
        
        # -------------------------------------------
        # 2. Get current model from broadcast state
        # -------------------------------------------
        broadcast_state = ctx.get_broadcast_state(self._model_state_desc)
        model_bytes = broadcast_state.get("current_model")
        
        has_trained_model = model_bytes is not None
        if model_bytes is None:
            # No model received yet - create default model
            model = self._create_default_model()
        else:
            model = pickle.loads(model_bytes)
        
        # ------------------
        # 3. Run inference
        # ------------------
        features_2d = value.features.reshape(1, -1)
        
        # Get prediction
        predicted_label = int(model.predict(features_2d)[0])
        
        # Calculate uncertainty score (for active learning)
        uncertainty = self._calculate_uncertainty(model, features_2d)
        
        # ----------------------------------------------------------------
        # 4. Apply labeling budget (token bucket + uncertainty threshold)
        # ----------------------------------------------------------------
        should_label = self._should_label_sample(
            uncertainty=uncertainty,
            curr_tokens=curr_tokens,
            ctx=ctx,
            has_trained_model=has_trained_model,
        )
        
        # Consume token if labeled
        if should_label and curr_tokens > 0:
            curr_tokens -= 1
            token_state.update(curr_tokens)
        
        # ----------------------------------------------------
        # 5. Emit labeled sample to side output (if selected)
        # ----------------------------------------------------
        if should_label:
            labeled_sample = LabeledSample(
                features=value.features,
                true_label=value.true_label,
                arrival_idx=value.idx,
                uncertainty_score=uncertainty,
                source_time_ms=value.emit_time_ms
            )
            # PyFlink side outputs are emitted by yielding ``(OutputTag, value)``
            # from the process function, not via ``ctx.output(...)``.
            yield self._labeled_output_tag, pickle.dumps(labeled_sample)
        
        # --------------------------------
        # 6. Calculate latency metrics
        # --------------------------------
        inference_end_ms = time.time() * 1000
        processing_latency_ms = inference_end_ms - inference_start_ms
        end_to_end_latency_ms = inference_end_ms - value.emit_time_ms
        
        # Track latency for percentile calculation
        self._track_latency(processing_latency_ms, ctx)
        
        # --------------------------------------------
        # 7. Calculate confidence score for output
        # --------------------------------------------
        confidence = self._calculate_confidence(model, features_2d)
        
        # ---------------------------------
        # 8. Log throughput periodically
        # ---------------------------------
        if curr_total % 500 == 0:
            self._log_throughput(curr_total)
        
        # -------------------------------------
        # 9. Yield prediction for main output
        # -------------------------------------
        yield InferencePrediction(
            idx=value.idx,
            predicted_label=predicted_label,
            true_label=value.true_label,
            confidence=confidence,
            is_labeled=should_label,
            latency_ms=end_to_end_latency_ms
        )
    
    def process_broadcast_element(
        self,
        value: ModelUpdate,
        ctx: KeyedBroadcastProcessFunction.Context
    ) -> None:
        """
        Process model updates broadcast from training operator
        """
        broadcast_state = ctx.get_broadcast_state(self._model_state_desc)
        
        # Store model and metadata in broadcast state
        broadcast_state.put("current_model", value.model_bytes)
        broadcast_state.put("current_step", pickle.dumps(value.step))
        broadcast_state.put("current_accuracy", pickle.dumps(value.accuracy))
        broadcast_state.put("update_timestamp", pickle.dumps(value.timestamp_ms))
        
        # Log model update (sparse logging to avoid noise)
        if value.step % 10 == 0:
            print(f"[Inference] Model updated - Step {value.step}, "
                  f"Accuracy: {value.accuracy:.4f}")
    
    def _should_label_sample(
        self,
        uncertainty: float,
        curr_tokens: int,
        ctx: Optional[KeyedBroadcastProcessFunction.Context] = None,
        has_trained_model: bool = True,
    ) -> bool:
        """
        Determine if a sample should be labeled based on token budget.
        
        Args:
            uncertainty: Uncertainty score (0-1, higher = more uncertain)
            curr_tokens: Number of tokens remaining in current window
            ctx: Flink context (unused, kept for API consistency)
            
        Returns:
            True if sample should be labeled, False otherwise
        """
        if curr_tokens <= 0:
            return False

        # Bootstrap training before any real model has been broadcast. The
        # dummy SGDClassifier can be overconfident, so uncertainty alone can
        # otherwise prevent all labels and starve the training operator.
        if not has_trained_model:
            return True

        # Get uncertainty threshold from config
        threshold = getattr(self.config, 'uncertainty_threshold', 0.5)
        
        # Label only if we have tokens AND uncertainty exceeds threshold
        return uncertainty > threshold
    
    def _create_default_model(self) -> SGDClassifier:
        """
        Create and initialize a default SGDClassifier
        """
        model = SGDClassifier(
            loss='log_loss',
            learning_rate='optimal',
            eta0=0.01,
            random_state=self.config.random_seed,
            warm_start=True
        )
        
        # Partial fit on dummy data to initialize classes 0-9
        dummy_features = np.zeros((1, 784), dtype=np.float32)
        dummy_labels = np.array([0])
        model.partial_fit(dummy_features, dummy_labels, classes=np.arange(10))
        
        return model
    
    def _calculate_uncertainty(self, model: SGDClassifier, features: np.ndarray) -> float:
        """
        Calculate uncertainty score for active learning.
        
        Returns:
            Uncertainty score in [0, 1] where higher = more uncertain
        """
        try:
            if hasattr(model, 'predict_proba'):
                # manual implementation - functions the same as ModAL
                #probabilities = model.predict_proba(features)[0]
                #uncertainty = 1.0 - np.max(probabilities)

                # implementation with ModAL - still requires 'predict_proba'
                uncertainty = classifier_uncertainty(model, features)

            else:
                # Fall back to decision function
                decision = model.decision_function(features)[0]
                # Convert to probability using sigmoid
                prob_max = 1.0 / (1.0 + np.exp(-np.max(np.abs(decision))))
                uncertainty = 1.0 - prob_max
        except Exception as e:
            # Default to moderate uncertainty if calculation fails
            uncertainty = 0.5
            
        return float(uncertainty)
    
    def _calculate_confidence(self, model: SGDClassifier, features: np.ndarray) -> float:
        """
        Calculate confidence score for the prediction output.
        
        Returns:
            Confidence score in [0, 1] where higher = more confident
        """
        try:
            if hasattr(model, 'predict_proba') and model.predict_proba is not None:
                confidence = float(np.max(model.predict_proba(features)[0]))
            else:
                decision = model.decision_function(features)[0]
                confidence = float(1.0 / (1.0 + np.exp(-np.max(np.abs(decision)))))
        except Exception:
            confidence = 0.5
            
        return confidence
    
    def _track_latency(self, latency_ms: float, ctx: KeyedBroadcastProcessFunction.Context) -> None:
        """
        Track inference latency for percentile calculation
        """
        latency_state = self._resolve_latency_state(ctx)

        # Add new latency
        latency_state.add(latency_ms)

        # Bound list size to prevent unbounded state growth
        latencies = self._latency_values(latency_state)
        if len(latencies) > 1000:
            # Keep only most recent 1000
            latency_state.clear()
            for lat in latencies[-1000:]:
                latency_state.add(lat)
    
    def _log_throughput(self, total_processed: int) -> None:
        """
        Log pipeline throughput for metrics
        """
        curr_time = time.time()
        
        if self._throughput_last_time is None:
            self._throughput_last_time = curr_time
            self._throughput_counter = 0
            return
        
        time_delta = curr_time - self._throughput_last_time
        if time_delta > 0:
            throughput = 500.0 / time_delta  # 500 records since last log
            print(f"[Inference] Pipeline throughput: {throughput:.2f} records/sec "
                  f"(total: {total_processed})")
            
            # Reset for next interval
            self._throughput_last_time = curr_time
        else:
            self._throughput_counter += 500
    
    def get_latency_metrics(self, ctx: KeyedBroadcastProcessFunction.Context) -> dict:
        """
        Compute latency percentiles from tracked latencies
        """
        latency_state = self._resolve_latency_state(ctx)

        latencies = self._latency_values(latency_state)

        if not latencies:
            return {"latency_p50": 0.0, "latency_p99": 0.0, "latency_mean": 0.0}
        
        latencies_array = np.array(latencies)
        return {
            "latency_p50": float(np.percentile(latencies_array, 50)),
            "latency_p99": float(np.percentile(latencies_array, 99)),
            "latency_mean": float(np.mean(latencies_array)),
            "num_samples": len(latencies)
        }

    def _resolve_latency_state(self, ctx):
        """Prefer the operator-owned list state, with a mock-friendly fallback."""
        get_state = getattr(ctx, "get_state", None)
        if callable(get_state):
            candidate = get_state(self._latency_state_desc)
            if candidate is not None:
                return candidate
        return self._latency_state

    @staticmethod
    def _latency_values(latency_state) -> list[float]:
        """Return concrete latency values even when the state handle is a Mock."""
        if latency_state is None or not hasattr(latency_state, "get"):
            return []

        raw_values = latency_state.get()
        if raw_values is None:
            return []

        try:
            return list(raw_values)
        except TypeError:
            return []


# ----------------------------------------
# Helper function for pipeline assembly
# ----------------------------------------

def attach_inference_operator(
    data_stream,
    broadcast_stream,
    config: StreamMLConfig
):
    """
    Attach inference operator to data stream and broadcast stream
    """
    inference_func = InferenceLabelingFunction(config)
    
    # Connect data stream with broadcast stream
    connected_stream = data_stream.connect(broadcast_stream)
    
    # Key data stream by partition
    keyed_stream = connected_stream.key_by(
        lambda record: record.idx % config.parallelism,
        lambda broadcast: 0
    )
    
    # Apply KeyedBroadcastProcessFunction
    main_output = keyed_stream.process(
        inference_func,
        output_type=Types.PICKLED_BYTE_ARRAY()
    )
    
    # Get side output for labeled samples
    labeled_output = main_output.get_side_output(inference_func._labeled_output_tag)
    
    return main_output, labeled_output
