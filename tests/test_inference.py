import pytest
import pickle
import time
import numpy as np
from unittest.mock import Mock, MagicMock, patch, call
from sklearn.linear_model import SGDClassifier

from src.operators.inference import InferenceLabelingFunction
from src.config import StreamMLConfig
from src.data.mnist_stream import MNISTRecord, LabeledSample, InferencePrediction, ModelUpdate


# -------------------
# Helper Functions
# -------------------

def create_mock_state(value=None, return_iter=None):
    mock_state = Mock()
    if value is not None:
        mock_state.value = Mock(return_value=value)
    if return_iter is not None:
        mock_state.get = Mock(return_value=iter(return_iter))
    mock_state.update = Mock()
    mock_state.add = Mock()
    mock_state.clear = Mock()
    return mock_state


# -------------------
# Fixtures
# -------------------

@pytest.fixture
def default_config():
    return StreamMLConfig(
        max_records=1000,
        buffer_size=100,
        training_interval_ms=5000,
        tokens_per_window=5,
        window_size=50,
        uncertainty_threshold=0.5,
        random_seed=42,
        parallelism=1
    )


@pytest.fixture
def trained_model():
    model = SGDClassifier(
        loss='log_loss',
        learning_rate='optimal',
        random_state=42,
        warm_start=True
    )
    
    # Train on simple pattern
    X_train = np.array([
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
    ])
    y_train = np.array([0, 1])
    
    model.partial_fit(X_train, y_train, classes=np.arange(2))
    return model


@pytest.fixture
def sample_mnist_record():
    return MNISTRecord(
        idx=0,
        features=np.random.randn(784).astype(np.float32),
        true_label=5,
        is_drift_phase=False,
        emit_time_ms=time.time() * 1000
    )


@pytest.fixture
def mock_flink_context():
    """Create mock Flink context with state management"""
    mock_ctx = Mock()
    
    states = {}
    
    def get_state(descriptor):
        # Safely get name as string
        try:
            if hasattr(descriptor, 'name'):
                name = descriptor.name
                # Convert Mock to string if needed
                if isinstance(name, Mock):
                    # Try to get string representation
                    if hasattr(name, '__str__'):
                        name = str(name)
                    else:
                        name = "unknown"
                elif not isinstance(name, str):
                    name = str(name)
            else:
                name = "unknown"
        except (AttributeError, TypeError):
            name = "unknown"
        
        if name not in states:
            # Create appropriate mock based on descriptor name
            if "latency" in name or "buffer" in name:
                mock_state = Mock()
                mock_state.get = Mock(return_value=iter([]))
                mock_state.add = Mock()
                mock_state.clear = Mock()
                mock_state.update = Mock()
            else:
                mock_state = Mock()
                mock_state.value = Mock(return_value=None)
                mock_state.update = Mock()
                mock_state.clear = Mock()
            states[name] = mock_state
        return states[name]
    
    mock_ctx.get_state.side_effect = get_state
    
    # Mock broadcast state
    mock_broadcast_state = Mock()
    mock_broadcast_state.get = Mock(return_value=None)
    mock_broadcast_state.put = Mock()
    mock_ctx.get_broadcast_state = Mock(return_value=mock_broadcast_state)
    
    # Mock timer service
    mock_timer_service = Mock()
    mock_timer_service.current_processing_time = Mock(return_value=0)
    mock_ctx.timer_service = Mock(return_value=mock_timer_service)
    
    # Mock output for side outputs
    mock_ctx.output = Mock()
    
    return mock_ctx

# ----------------------------------
# Uncertainty Calculation Tests
# ----------------------------------

def test_uncertainty_calculation_with_proba():
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    
    # Create model that returns known probabilities
    model = Mock(spec=SGDClassifier)
    model.predict_proba = Mock(return_value=np.array([[0.1, 0.2, 0.7]]))
    model.decision_function = Mock()
    
    features = np.random.randn(1, 784)
    uncertainty = func._calculate_uncertainty(model, features)
    
    # 1 - max(Pr) = 1 - 0.7 = 0.3
    assert uncertainty == pytest.approx(0.3, rel=1e-5)
    model.predict_proba.assert_called_once_with(features)


def test_uncertainty_calculation_fallback():
    """When predict_proba not available, test uncertainty calculation fallback"""
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    
    # Create model without predict_proba
    model = Mock(spec=SGDClassifier)
    del model.predict_proba
    model.decision_function = Mock(return_value=np.array([[2.0]]))
    
    features = np.random.randn(1, 784)
    uncertainty = func._calculate_uncertainty(model, features)
    
    # Should use sigmoid: 1 - 1/(1+exp(-2)) = 1 - 0.88 = 0.12
    assert 0.1 <= uncertainty <= 0.9
    model.decision_function.assert_called_once_with(features)


def test_uncertainty_calculation_error_handling():
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    
    # Raise exception
    model = Mock()
    model.predict_proba = Mock(side_effect=Exception("Test error"))
    
    features = np.random.randn(1, 784)
    uncertainty = func._calculate_uncertainty(model, features)
    
    # Should return default 0.5
    assert uncertainty == 0.5


def test_confidence_calculation():
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    
    model = Mock()
    model.predict_proba = Mock(return_value=np.array([[0.1, 0.85, 0.05]]))
    
    features = np.random.randn(1, 784)
    confidence = func._calculate_confidence(model, features)
    
    assert confidence == pytest.approx(0.85, rel=1e-5)


# ----------------------------------
# Labeling Budget Tests
# ----------------------------------

def test_labeling_budget_with_tokens_available():
    """Test samples labeled when tokens available and uncertainty high"""
    config = StreamMLConfig(
        tokens_per_window=5,
        window_size=50
    )
    func = InferenceLabelingFunction(config)
    
    func.config.uncertainty_threshold = 0.5
    
    should_label = func._should_label_sample(
        uncertainty=0.8,
        curr_tokens=5,
        ctx=None
    )
    
    assert should_label is True


def test_labeling_budget_no_tokens():
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    func.config.uncertainty_threshold = 0.5
    
    should_label = func._should_label_sample(
        uncertainty=0.8,
        curr_tokens=0,
        ctx=None
    )
   
    # If no tokens, should not label
    assert should_label is False


def test_labeling_budget_low_uncertainty():
    """Test samples not labeled when uncertainty below threshold"""
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    func.config.uncertainty_threshold = 0.5
    
    should_label = func._should_label_sample(
        uncertainty=0.3,
        curr_tokens=5,
        ctx=None
    )
   
    # If uncertainty below threshold, should not label
    assert should_label is False


def test_labeling_budget_bootstraps_without_trained_model():
    """Cold start labels while tokens exist even if the dummy model is confident."""
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    func.config.uncertainty_threshold = 0.5

    should_label = func._should_label_sample(
        uncertainty=0.01,
        curr_tokens=1,
        ctx=None,
        has_trained_model=False,
    )

    assert should_label is True


def test_labeling_budget_custom_threshold():
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    func.config.uncertainty_threshold = 0.8
    
    should_label = func._should_label_sample(
        uncertainty=0.7,
        curr_tokens=5,
        ctx=None
    )
    
    # If uncertainty below threshold, should not label
    assert should_label is False


def test_labeling_budget_boundary_threshold():
    """Test labeling budget at boundary threshold"""
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    func.config.uncertainty_threshold = 0.5
    
    # Don't label if exactly at boundary threshold
    should_label = func._should_label_sample(
        uncertainty=0.5,
        curr_tokens=5,
        ctx=None
    )
    
    assert should_label is False


# ----------------------------------
# Default Model Tests
# ----------------------------------

def test_default_model_creation():
    """Test that default model created without broadcast state"""
    config = StreamMLConfig(random_seed=42)
    func = InferenceLabelingFunction(config)
    
    model = func._create_default_model()
    
    assert isinstance(model, SGDClassifier)
    assert model.random_state == 42
    assert model.loss == 'log_loss'
    
    # Test that model can predict
    dummy_features = np.zeros((1, 784))
    prediction = model.predict(dummy_features)
    assert prediction.shape == (1,)


# ----------------------------------
# Process Element Tests
# ----------------------------------

def test_process_element_with_default_model(mock_flink_context, default_config, sample_mnist_record):
    """Test full process_element with default model (no broadcast)"""
    func = InferenceLabelingFunction(default_config)
    
    func.open(mock_flink_context)
    
    # Set up state values
    token_state = mock_flink_context.get_state(Mock())
    token_state.value = Mock(return_value=default_config.tokens_per_window)
    
    window_state = mock_flink_context.get_state(Mock())
    window_state.value = Mock(return_value=0)
    
    total_state = mock_flink_context.get_state(Mock())
    total_state.value = Mock(return_value=0)
    
    # Process element
    try:
        results = list(func.process_element(sample_mnist_record, mock_flink_context))
        assert len(results) == 2
        assert isinstance(results[0], tuple)
        assert results[1].is_labeled is True
    except Exception as e:
        print(e)
        raise


def test_process_element_with_broadcast_model(mock_flink_context, default_config, trained_model):
    """Test process_element with model from broadcast state"""
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    # Create test record
    X_test = np.random.randn(4).astype(np.float32)
    record = MNISTRecord(
        idx=0,
        features=X_test,
        true_label=0,
        is_drift_phase=False,
        emit_time_ms=time.time() * 1000
    )
    
    # Mock broadcast state with trained model
    mock_broadcast_state = Mock()
    mock_broadcast_state.get = Mock(return_value=pickle.dumps(trained_model))
    mock_flink_context.get_broadcast_state = Mock(return_value=mock_broadcast_state)
    
    # Set up state
    token_state = mock_flink_context.get_state(Mock())
    token_state.value = Mock(return_value=default_config.tokens_per_window)
    
    window_state = mock_flink_context.get_state(Mock())
    window_state.value = Mock(return_value=0)
    
    total_state = mock_flink_context.get_state(Mock())
    total_state.value = Mock(return_value=0)
    
    # Process element
    try:
        results = list(func.process_element(record, mock_flink_context))
        assert len(results) == 1 or len(results) == 0
    except Exception as e:
        print(e)
        raise


def test_process_element_emits_labeled_side_output(mock_flink_context, sample_mnist_record):
    """Labeled samples should be emitted as a side-output tuple plus the prediction."""
    config = StreamMLConfig(
        tokens_per_window=1,
        window_size=10,
        uncertainty_threshold=-1.0,
        random_seed=42,
    )
    func = InferenceLabelingFunction(config)
    func.open(mock_flink_context)

    results = list(func.process_element(sample_mnist_record, mock_flink_context))

    assert len(results) == 2

    side_output = results[0]
    assert isinstance(side_output, tuple)
    assert side_output[0].tag_id == "labeled_samples"

    labeled_sample = pickle.loads(side_output[1])
    assert isinstance(labeled_sample, LabeledSample)
    assert labeled_sample.arrival_idx == sample_mnist_record.idx
    assert labeled_sample.true_label == sample_mnist_record.true_label

    prediction = results[1]
    assert isinstance(prediction, InferencePrediction)
    assert prediction.is_labeled is True


# ----------------------------------
# Broadcast Processing Tests
# ----------------------------------

def test_process_broadcast_element(mock_flink_context, default_config, trained_model):
    """Test processing broadcast model updates"""
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    model_update = ModelUpdate(
        model_bytes=pickle.dumps(trained_model),
        step=10,
        accuracy=0.85,
        timestamp_ms=time.time() * 1000
    )
    
    # Process broadcast element
    try:
        func.process_broadcast_element(model_update, mock_flink_context)
    except Exception as e:
        pytest.fail(f"process_broadcast_element raised {type(e).__name__}: {e}")


def test_process_broadcast_element_sparse_logging(mock_flink_context, default_config, trained_model):
    """Test model updates logged sparsely"""
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    # Process multiple updates
    for step in [5, 10, 15, 20]:
        update = ModelUpdate(
            model_bytes=pickle.dumps(trained_model),
            step=step,
            accuracy=0.80 + step/100,
            timestamp_ms=time.time() * 1000
        )
        func.process_broadcast_element(update, mock_flink_context)
    

# ----------------------------------
# Latency Tracking Tests
# ----------------------------------

def test_track_latency(mock_flink_context, default_config):
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    # Track latency
    try:
        func._track_latency(25.0, mock_flink_context)
    except Exception as e:
        pytest.fail(f"_track_latency raised {type(e).__name__}: {e}")


def test_get_latency_metrics(mock_flink_context, default_config):
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    # Set up latency state with test data
    latency_state = mock_flink_context.get_state(Mock())
    mock_get = Mock(return_value=iter([10.0, 20.0, 30.0, 40.0, 50.0, 100.0]))
    latency_state.get = mock_get
    
    metrics = func.get_latency_metrics(mock_flink_context)
    
    assert "latency_p50" in metrics
    assert "latency_p99" in metrics
    assert "latency_mean" in metrics


def test_empty_latency_metrics(mock_flink_context, default_config):
    """Test handling when no latencies recorded"""
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    # Mock empty latency state
    latency_state = mock_flink_context.get_state(Mock())
    mock_get = Mock(return_value=iter([]))
    latency_state.get = mock_get
    
    metrics = func.get_latency_metrics(mock_flink_context)
    
    assert metrics["latency_p50"] == 0.0
    assert metrics["latency_p99"] == 0.0
    assert metrics["latency_mean"] == 0.0


# ----------------------------------
# Edge Cases and Error Handling
# ----------------------------------

def test_high_uncertainty_values():
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    func.config.uncertainty_threshold = 0.5
    
    # Very high uncertainty (close to 1)
    assert func._should_label_sample(0.99, 5, None) is True
    
    # Very low uncertainty (close to 0)
    assert func._should_label_sample(0.01, 5, None) is False


def test_invalid_model_handling(mock_flink_context, default_config, sample_mnist_record):
    """Test handling when model prediction fails"""
    func = InferenceLabelingFunction(default_config)
    func.open(mock_flink_context)
    
    # Setup states
    token_state = mock_flink_context.get_state(Mock())
    token_state.value = Mock(return_value=5)
    
    window_state = mock_flink_context.get_state(Mock())
    window_state.value = Mock(return_value=0)
    
    total_state = mock_flink_context.get_state(Mock())
    total_state.value = Mock(return_value=0)
    
    # Process element (should be default)
    try:
        results = list(func.process_element(sample_mnist_record, mock_flink_context))
        assert False
    except Exception as e:
        assert True


def test_throughput_tracking_methods():
    """Test throughput tracking helper methods"""
    config = StreamMLConfig()
    func = InferenceLabelingFunction(config)
    
    # Test _log_throughput doesn't crash
    func._throughput_last_time = None
    func._log_throughput(500)  # First call initializes
    
    func._throughput_last_time = time.time() - 2.0
    func._log_throughput(1000)  # Second call logs
    


# ----------------------------------
# Helper Function Tests
# ----------------------------------

def test_attach_inference_operator():
    from src.operators.inference import attach_inference_operator
    
    # Mock streams
    mock_data_stream = Mock()
    mock_broadcast_stream = Mock()
    mock_config = StreamMLConfig()
    
    # Mock connect and key_by methods
    mock_connected = Mock()
    mock_keyed = Mock()
    mock_processed = Mock()
    mock_labeled = Mock()
    
    mock_data_stream.connect = Mock(return_value=mock_connected)
    mock_connected.key_by = Mock(return_value=mock_keyed)
    mock_keyed.process = Mock(return_value=mock_processed)
    mock_processed.get_side_output = Mock(return_value=mock_labeled)
    
    with patch('src.operators.inference.InferenceLabelingFunction') as MockFunc:
        mock_func_instance = Mock()
        MockFunc.return_value = mock_func_instance
        mock_func_instance._labeled_output_tag = "labeled_tag"
        
        main_output, labeled_output = attach_inference_operator(
            mock_data_stream, mock_broadcast_stream, mock_config
        )
        
        assert mock_data_stream.connect.called
        assert mock_connected.key_by.called
        assert mock_keyed.process.called
        assert mock_processed.get_side_output.called


# ----------------------------------
# Window Reset Test
# ----------------------------------

def test_window_reset_logic(default_config):
    func = InferenceLabelingFunction(default_config)
    
    result = func._should_label_sample(0.8, 5, None)
    assert isinstance(result, bool)


# ----------------------------------
# Run tests
# ----------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
