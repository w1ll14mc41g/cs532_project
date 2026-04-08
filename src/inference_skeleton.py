"""
Continual Learning Sampling: modAL uncertainty sampling for labeling budget.

Owner: Skye Iley
Responsibility: modAL UncertaintySampler integration

Design
------
(example from previous one -- update when done)
For local MiniCluster testing ``from_collection()`` is sufficient and no
explicit sleep is needed (the downstream operators become the bottleneck).
``MNISTSourceFunction`` is used when ``config.emission_rate_ms > 0`` and the
team wants to control ingestion throughput explicitly.

Type information
----------------
(example from source.py -- update when done)
PyFlink's Python DataStream API serialises Python objects via Pickle when
using ``Types.PICKLED_BYTE_ARRAY()`` (the default for custom Python objects).
All records in this pipeline use this type so that numpy arrays survive the
serialisation boundary.
"""

import sklearn
from modAL.uncertainty import classifier_uncertainty
import numpy as np
import scipy as sp
import threading
import time
#import pyflink as flink
from pyflink.datastream import StreamExecutionEnvironment, OutputTag, ProcessFunction
from pyflink.common.typeinfo import Types
from config import StreamMLConfig as config

uncertainty_side_tag = OutputTag("uncertainty", Types.PRIMITIVE_ARRAY(Types.DOUBLE()))

# Perform Inference

def inference_and_sample(classifier: sklearn.base.BaseEstimator, input: list | np.ndarray | sp.sparse.csr.csr_matrix):
    uncertainty = classifier_uncertainty(classifier, input)
    # will need to double-check axis when we have the model running.
    # takes the index of minimum uncertainty per-sample in the batch.
    pred_class_idxs = np.argmin(uncertainty)
    
    return (pred_class_idxs, uncertainty)

class Split(ProcessFunction):
    def process_element(pred_and_uncertainty: tuple[int, np.ndarray], ctx:ProcessFunction.Context):
        yield pred_and_uncertainty[0]
        yield uncertainty_side_tag, pred_and_uncertainty[1]



# example use within the stream
def run_example_stream_inference():
    model = sklearn.linear_model.SGDCLassifier(loss=config.sgd_loss, alpha=config.sgd_alpha, learning_rate=config.sgd_learning_rate, random_state=config.random_seed)
    env = StreamExecutionEnvironment.get_execution_environment()
    inference_stream = env.from_collection([1,2,3,4,5,1,2,3,4,5], type_info=Types.INT())

    inference_stream.flat_map(lambda x: inference_and_sample(model, x), output_type=Types.TUPLE(Types.INT(), Types.PRIMITIVE_ARRAY(Types.DOUBLE()))).process(Split(), Types.INT()) # --> this should output just the inference class numbers now
    uncertainty_stream = inference_stream.get_side_output(uncertainty_side_tag) # --> this should output the probabilities only

