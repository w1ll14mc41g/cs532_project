"""
Inference & Labeling Operator (KeyedBroadcastProcessFunction)

Owner: William Cai
Responsibility: SGDClassifier.predict() integration, output sink, MLflow latency logging

This operator handles:
  - Main output: Inference predictions to sink
  - Side output: Labeled samples to training operator
  - Broadcast state: Model updates from training operator
  - Token bucket labeling budget with uncertainty sampling

Design
------
Uses KeyedBroadcastProcessFunction to:
  - Maintain per-key state for token bucket counters
  - Receive broadcast model updates from training operator
  - Emit labeled samples to side output for training
  - Emit predictions to main output for downstream sinks

The operator is keyed by sample index modulo parallelism to distribute
state across operator instances while maintaining single task-slot
semantics (parallelism=1 recommended for the project).

Type information
----------------
All records are serialized using Types.PICKLED_BYTE_ARRAY() to preserve
numpy arrays and custom objects across the serialization boundary.
"""

from __future__ import annotations

import pickle
import time
from typing import Iterable, Optional, List

import numpy as np
from pyflink.datastream import KeyedBroadcastProcessFunction, RuntimeContext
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
    def __init__(self, config: StreamMLConfig):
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
        
    def process_element(
        self,
        value: MNISTRecord,
        ctx: KeyedBroadcastProcessFunction.Context
    ) -> Iterable[InferencePrediction]:
        """
        Process each MNIST record: run inference and decide whether to label.

        Args:
            value: Incoming MNISTRecord with features and metadata
            ctx: Context providing access to state and timers
            
        Yields:
            InferencePrediction for the main output stream
        """
        # Start timing for latency measurement
        inference_start_ms = time.time() * 1000
        
        # 1. Obtain or initialize state
        token_state = ctx.get_state(self._token_state_desc)
        window_state = ctx.get_state(self._window_counter_desc)
        total_state = ctx.get_state(self._total_processed_desc)
        
        current_tokens = token_state.value()
        if current_tokens is None:
            current_tokens = self.config.tokens_per_window
            token_state.update(current_tokens)
            
        current_window_count = window_state.value()
        if current_window_count is None:
            current_window_count = 0
            
        current_total = total_state.value()
        if current_total is None:
            current_total = 0
        
        # Update counters
        current_window_count += 1
        current_total += 1
        window_state.update(current_window_count)
        total_state.update(current_total)
        
        # Check if need to reset window (replenish tokens)
        if current_window_count > self.config.window_size:
            current_window_count = 1
            current_tokens = self.config.tokens_per_window
            window_state.update(current_window_count)
            token_state.update(current_tokens)
        
        # 2. Get current model from broadcast state
        broadcast_state = ctx.get_broadcast_state(self._model_state_desc)
        model_bytes = broadcast_state.get("current_model")
        
        if model_bytes is None:
            # No model received yet - create default model
            model = self._create_default_model()
            step = 0
        else:
            model = pickle.loads(model_bytes)
            step = broadcast_state.get("current_step")
            step = pickle.loads(step) if step is not None else 0
        
        # 3. Run inference
        features_2d = value.features.reshape(1, -1)
        
        # Get prediction
        predicted_label = int(model.predict(features_2d)[0])
        
        # Calculate uncertainty score (for active learning)
        uncertainty = self._calculate_uncertainty(model, features_2d)
        
        # 4. Apply labeling budget (token bucket + uncertainty threshold)
        uncertainty_threshold = getattr(self.config, 'uncertainty_threshold', 0.5)
        
        should_label = (
            current_tokens > 0 and 
            uncertainty > uncertainty_threshold
        )
        
        # Consume token if labeled
        if should_label:
            current_tokens -= 1
            token_state.update(current_tokens)
        
        # 5. Emit labeled sample to side output (if selected)
        if should_label:
            labeled_sample = LabeledSample(
                features=value.features,
                true_label=value.true_label,
                arrival_idx=value.idx,
                uncertainty_score=uncertainty,
                source_time_ms=value.emit_time_ms
            )
            ctx.output(self._labeled_output_tag, pickle.dumps(labeled_sample))
        
        # 6. Calculate latency metrics
        inference_end_ms = time.time() * 1000
        processing_latency_ms = inference_end_ms - inference_start_ms
        end_to_end_latency_ms = inference_end_ms - value.emit_time_ms
        
        # Track latency for percentile calculation
        self._track_latency(processing_latency_ms, ctx)
        
        # 7. Calculate confidence score for output
        confidence = self._calculate_confidence(model, features_2d)
        
        # 8. Log throughput periodically
        if current_total % 500 == 0:
            self._log_throughput(current_total)
        
        # 9. Yield prediction for main output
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
        Process model updates broadcast from training operator.
        
        Args:
            value: ModelUpdate containing serialized model and metadata
            ctx: Broadcast context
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
    
    def on_timer(self, timestamp: int, ctx: KeyedBroadcastProcessFunction.Context) -> None:
        """
        Timer callback for periodic tasks (e.g., metrics reporting).
        
        Currently unused but can be extended for periodic metric logging.
        
        Args:
            timestamp: Scheduled timer timestamp
            ctx: Context for state access
        """
        # Can be used for periodic metric reporting
        pass
    
    def _create_default_model(self) -> SGDClassifier:
        """
        Create and initialize default SGDClassifier.
        
        The model is initialized with dummy data to set up the expected
        class labels (0-9 for MNIST).
        
        Returns:
            Initialized SGDClassifier ready for partial_fit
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
        
        For SGDClassifier with log_loss, uses 1 - max(probability) if
        probabilities are available, otherwise falls back to sigmoid of
        decision function.
        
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
                # Convert to probability-like score using sigmoid
                prob_max = 1.0 / (1.0 + np.exp(-np.max(np.abs(decision))))
                uncertainty = 1.0 - prob_max
        except Exception as e:
            # Default to moderate uncertainty if calculation fails
            uncertainty = 0.5
            
        return float(uncertainty)
    
    def _calculate_confidence(self, model: SGDClassifier, features: np.ndarray) -> float:
        """
        Calculate confidence score for prediction output.
        
        Returns:
            Confidence score in [0, 1] where higher = more confident
        """
        try:
            if hasattr(model, 'predict_proba'):
                confidence = float(np.max(model.predict_proba(features)[0]))
            else:
                decision = model.decision_function(features)[0]
                confidence = float(1.0 / (1.0 + np.exp(-np.max(np.abs(decision)))))
        except Exception:
            confidence = 0.5
            
        return confidence
    
    def _track_latency(self, latency_ms: float, ctx: KeyedBroadcastProcessFunction.Context) -> None:
        """
        Track inference latency for percentile calculation.
        
        Maintains a bounded list of recent latencies (max 1000 samples).
        
        Args:
            latency_ms: Processing latency in milliseconds
            ctx: Context for accessing state
        """
        latency_state = ctx.get_state(self._latency_state_desc)
        
        # Add new latency
        latency_state.add(latency_ms)
        
        # Bound list size to prevent unbounded state growth
        # Collect all latencies to check size (ListState doesn't have size())
        latencies = list(latency_state.get())
        if len(latencies) > 1000:
            # Keep only the most recent 1000
            latency_state.clear()
            for lat in latencies[-1000:]:
                latency_state.add(lat)
    
    def _log_throughput(self, total_processed: int) -> None:
        """
        Log pipeline throughput for metrics.
        
        Throughput is calculated as records processed per second.
        
        Args:
            total_processed: Total number of records processed so far
        """
        current_time = time.time()
        
        if self._throughput_last_time is None:
            self._throughput_last_time = current_time
            self._throughput_counter = 0
            return
        
        time_delta = current_time - self._throughput_last_time
        if time_delta > 0:
            throughput = 500.0 / time_delta  # 500 records since last log
            print(f"[Inference] Pipeline throughput: {throughput:.2f} records/sec "
                  f"(total: {total_processed})")
            
            # Reset for next interval
            self._throughput_last_time = current_time
        else:
            self._throughput_counter += 500
    
    def get_latency_metrics(self, ctx: KeyedBroadcastProcessFunction.Context) -> dict:
        """
        Compute latency percentiles from tracked latencies.
        
        Args:
            ctx: Context for accessing state
            
        Returns:
            Dictionary with p50 and p99 latency metrics
        """
        latency_state = ctx.get_state(self._latency_state_desc)
        
        latencies = list(latency_state.get()) if latency_state.get() is not None else []
        
        if not latencies:
            return {"latency_p50": 0.0, "latency_p99": 0.0, "latency_mean": 0.0}
        
        latencies_array = np.array(latencies)
        return {
            "latency_p50": float(np.percentile(latencies_array, 50)),
            "latency_p99": float(np.percentile(latencies_array, 99)),
            "latency_mean": float(np.mean(latencies_array)),
            "num_samples": len(latencies)
        }


def attach_inference_operator(
    data_stream,
    broadcast_stream,
    config: StreamMLConfig
):
    """
    Helper function for pipeline assembly:
    Attach inference operator to the data stream and broadcast stream.
    
    This function handles the proper keying and connection of the streams
    for use in the main pipeline.
    
    Args:
        data_stream: Source stream of MNISTRecord objects
        broadcast_stream: Broadcast stream of ModelUpdate objects from training
        config: StreamMLConfig with all parameters
        
    Returns:
        Tuple of (main_output_stream, labeled_side_output_stream)
        
    Usage:
        predictions, labeled_samples = attach_inference_operator(
            source_stream, 
            training_broadcast, 
            config
        )
    """
    inference_func = InferenceLabelingFunction(config)
    
    # Connect data stream with broadcast stream
    connected_stream = data_stream.connect(broadcast_stream)
    
    # Key data stream by partition (sample index modulo parallelism)
    # Ensures records with same key go to same operator instance
    # Broadcast stream goes to all partitions (ignore key selector)
    keyed_stream = connected_stream.key_by(
        # Key selector for data stream
        lambda record: record.idx % config.parallelism,
        # Key selector for broadcast stream (goes to all)
        lambda broadcast: 0
    )
    
    # Apply KeyedBroadcastProcessFunction
    # Output type: pickled InferencePrediction
    main_output = keyed_stream.process(
        inference_func,
        output_type=Types.PICKLED_BYTE_ARRAY()
    )
    
    # Get side output for labeled samples (goes to training operator)
    labeled_output = main_output.get_side_output(inference_func._labeled_output_tag)
    
    return main_output, labeled_output

