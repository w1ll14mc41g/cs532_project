from pyflink.datastream import StreamExecutionEnvironment, OutputTag
from src.active_learning.labeling_budget import LabelBudget
from src.operators.training import TrainingFunction
from pyflink.common import Types, Row
from src.data.mnist_stream import LabeledSample, MNISTRecord
from src.active_learning.labeling_budget import LabelBudget
from src.operators.inference import InferenceLabelingFunction
import numpy as np
from pyflink.datastream.state import MapStateDescriptor

def build_pipeline():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    labeled_output_tag = OutputTag(
        "labeled_samples",
        Types.PICKLED_BYTE_ARRAY()
    )

    # 1. MAIN DATA FLOW (Training Data)
    data = [
        MNISTRecord(idx=0, features=np.array([0.1, 0.2]), true_label=3, is_drift_phase=False, emit_time_ms=0),
        MNISTRecord(idx=1, features=np.array([0.3, 0.4]), true_label=1, is_drift_phase=False, emit_time_ms=0),
        MNISTRecord(idx=2, features=np.array([0.5, 0.6]), true_label=2, is_drift_phase=False, emit_time_ms=0),
        MNISTRecord(idx=3, features=np.array([0.7, 0.8]), true_label=4, is_drift_phase=False, emit_time_ms=0)
    ]
    

    
    type_info = Types.ROW_NAMED(
        ["idx", "features", "true_label", "is_drift_phase", "emit_time_ms"],
        [Types.INT(), Types.PRIMITIVE_ARRAY(Types.FLOAT()), Types.INT(), Types.BOOLEAN(), Types.FLOAT()]
    )

    stream = env.from_collection(data, type_info=type_info)
    inference_stream = stream.key_by(lambda x: 0).process(InferenceLabelingFunction)
    labeled_stream = inference_stream.get_side_output(labeled_output_tag).key(lambda x: 0).process(LabelBudget())

    # 2. BROADCAST FLOW (Weight Updates)
    # We prevent Java serialization errors by using `Row` instead of a dictionary (`dict`).
    weight_data = [
        Row(version=1.1, coeffs=[0.1, 0.5]),
        Row(version=1.2, coeffs=[0.2, 0.4])
    ]
    
    # Type schema for broadcast data
    weight_type_info = Types.ROW_NAMED(
        ["version", "coeffs"],
        [Types.FLOAT(), Types.BASIC_ARRAY(Types.FLOAT())]
    )

    weight_stream = env.from_collection(
        weight_data, 
        type_info=weight_type_info
    )

    # Descriptor for Broadcast State
    # NOTE: The type of `weights_desc` in `operators/training.py` must be the same as the type here!
    weights_desc = MapStateDescriptor(
        "model_weights", 
        Types.STRING(), 
        weight_type_info
    )

    # Mark the stream as broadcast.
    broadcast_weights = weight_stream.broadcast(weights_desc)

    # 3. Merging Two Flows (Connect)
    trained = labeled_stream \
        .key_by(lambda x: 0) \
        .connect(broadcast_weights) \
        .process(TrainingFunction())

    trained.print()
    return env

if __name__ == "__main__":
    env = build_pipeline()
    env.execute("Active Learning Training Pipeline with Broadcast")