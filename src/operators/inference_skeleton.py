

import sklearn
from modAL.uncertainty import classifier_uncertainty
import numpy as np
import scipy as sp
import threading
import time
#import pyflink as flink
from pyflink.datastream import StreamExecutionEnvironment, OutputTag, ProcessFunction, FlatMapFunction, RuntimeContext
from pyflink.datastream.state import ValueStateDescriptor
from pyflink.common.typeinfo import Types
from config import StreamMLConfig as config
from active_learning.labeling_budget import LabelBudget

uncertainty_side_tag = OutputTag("uncertainty", Types.PRIMITIVE_ARRAY(Types.DOUBLE()))



# --------- Inference Functions ---------

def inference_and_sample(classifier: sklearn.base.BaseEstimator, input: list | np.ndarray | sp.sparse.csr.csr_matrix):
    # runs inference using classifier_uncertainty to get the uncertainty values (classifier_uncertainty actually uses the
    # underlying predict_proba from sklearn, the same logic as used in regular inference. We can modify this if necessary)
    uncertainty = classifier_uncertainty(classifier, input)
    # takes the index of minimum uncertainty per-sample in the batch, which should be the "most certain" or best class
    pred_class_idx = np.argmin(uncertainty)
    # returns both the class and uncertainty values. Uncertainty values will eventually be split off into another stream.
    # Might need to change uncertainty values from the whole array to just the minimum value (as opposed to the minimum index which is the pred_class_idx)
    return (pred_class_idx, uncertainty)

# a ProcessFunction to split a stream containing a tuple of class indexes and uncertainty values into two separate streams
# the predicted class index will remain in the primary stream, while the uncertainty will be sent to a "side" stream
class Split(ProcessFunction):
    def process_element(pred_and_uncertainty: tuple[int, np.ndarray], ctx:ProcessFunction.Context):
        yield pred_and_uncertainty[0]
        yield uncertainty_side_tag, pred_and_uncertainty[1]




# example use within the stream(s)
def run_example_stream_inference():
    # example model, we are assuming it is pre-trained to some degree at this point
    model = sklearn.linear_model.SGDCLassifier(loss=config.sgd_loss, alpha=config.sgd_alpha, learning_rate=config.sgd_learning_rate, random_state=config.random_seed)
    
    # setting up the DataStream. This will be our main input stream sent to inference.
    env = StreamExecutionEnvironment.get_execution_environment()
    inference_stream = env.from_collection([1,2,3,4,5,1,2,3,4,5], type_info=Types.INT())

    # runs inference+uncertainty on the input stream, then splits off the uncertainty values into its own stream
    inference_stream.flat_map(lambda x: inference_and_sample(model, x), output_type=Types.TUPLE(Types.INT(), Types.PRIMITIVE_ARRAY(Types.DOUBLE()))).process(Split(), Types.INT()) # --> this should output just the inference class numbers now
    uncertainty_stream = inference_stream.get_side_output(uncertainty_side_tag) # --> this should output the probabilities only, to be sent to the label budget manager

    # this is the code that filters by the labeling budget to be sent to the labeler.
    # (key may not be necessary) Makes sure the stream of uncertainty values follows the labeling budget
    labeler_input = uncertainty_stream.keyBy(lambda x: x).flat_map(LabelBudget())

    
