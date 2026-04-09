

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
from data.mnist_stream import MNISTRecord, InferencePrediction, LabeledSample

# defining composite typse in PyFlink to match the input of MNISTRecords and output of LabeledSample and InferencePrediction
MNIST_RECORD = Types.ROW([Types.INT(),Types.PRIMITIVE_ARRAY(Types.DOUBLE()),Types.INT(),Types.BOOLEAN(),Types.DOUBLE()])
LABELED_SAMPLE = Types.ROW([Types.PRIMITIVE_ARRAY(Types.DOUBLE()),Types.INT(),Types.INT(),Types.DOUBLE(), Types.DOUBLE])
INFERENCE_PREDICTION = Types.ROW([Types.INT(),Types.INT(),Types.INT(),Types.DOUBLE(),Types.BOOLEAN(),Types.DOUBLE()])
# side tag for labeling_budget input stream
uncertainty_side_tag = OutputTag("uncertainty", Types.PRIMITIVE_ARRAY(Types.DOUBLE()))

"""
Skye Notes: 
    I have implemented inference here in such a way it calculates both the classifier uncertainty and predicted class in the same step
    While this has the potential to take a bit longer than using only the built in predict() method, it does avoid having to 
    re-calculate the uncertainty, which would be slower and more expensive (unless we want to duplicate the input stream having one for 
    inference and one for checking uncertainties, which is not very efficient and could lead to scheduling issues Between uncertainty + 
    inference subsytems). It is also necessary if we want to include a confidence score with inference results.
"""
# --------- Inference Functions ---------

def inference_and_sample(classifier: sklearn.base.BaseEstimator, input: MNISTRecord):
    # runs inference using classifier_uncertainty to get the uncertainty values (classifier_uncertainty actually uses the
    # underlying predict_proba from sklearn. We can modify this if necessary)
    uncertainty = classifier_uncertainty(classifier, input.features)
    # takes the index of minimum uncertainty per-sample in the batch, which will be the same class predicted if using predict()
    pred_class_idx = np.argmin(uncertainty)
    # takes the uncertainty value of the predicted class
    pred_class_uncertainty = np.min(uncertainty)
    # leaving is_labeled and latency_ms as default values because implementation will vary depending on other factors. Will fix later.
    idxOutput = InferencePrediction(idx=input.idx, predicted_label=pred_class_idx, true_label=input.true_label, confidence=1-pred_class_uncertainty, is_labeled=False,latency_ms=0.00)
    #leaving arrival_idx to be added when it arrives at the training buffer/system
    uncertaintyOutput = LabeledSample(features=input.features, true_label=input.true_label, arrival_idx=-1,uncertainty_score=pred_class_uncertainty)
    # returns both the class and uncertainty values. Uncertainty values will eventually be split off into another stream.
    return (idxOutput, uncertaintyOutput)

# a ProcessFunction to split a stream containing a tuple of inference data and uncertainty data into two separate streams
# the predicted class index will remain in the primary stream, while the uncertainty will be sent to a "side" stream
class Split(ProcessFunction):
    def process_element(pred_and_uncertainty: tuple[InferencePrediction, LabeledSample], ctx:ProcessFunction.Context):
        yield pred_and_uncertainty[0]
        yield uncertainty_side_tag, pred_and_uncertainty[1]




# example use within the stream(s)
def run_example_stream_inference():

    

    # example model, we are assuming it is pre-trained to some degree at this point
    model = sklearn.linear_model.SGDCLassifier(loss=config.sgd_loss, alpha=config.sgd_alpha, learning_rate=config.sgd_learning_rate, random_state=config.random_seed)
    
    # setting up the DataStream. This will be our main input stream sent to inference. Will need to change type to MNIST_RECORD for the mnist data
    env = StreamExecutionEnvironment.get_execution_environment()
    inference_stream = env.from_collection([record1, record2, record3, record4, record5], type_info=MNIST_RECORD)

    # runs inference+uncertainty on the input stream, then splits off the uncertainty values into its own stream - 
    inference_stream.flat_map(lambda x: inference_and_sample(model, x), output_type=Types.TUPLE(INFERENCE_PREDICTION, LABELED_SAMPLE)).process(Split(), output_type=INFERENCE_PREDICTION).print() # --> this should output just the inference data now
    uncertainty_stream = inference_stream.get_side_output(uncertainty_side_tag) # --> this should output the probabilities only, to be sent to the label budget manager

    # this is the code that filters by the labeling budget to be sent to the training system/buffer.
    # (key may not be necessary) Makes sure the stream of uncertainty values follows the labeling budget
    training_input = uncertainty_stream.keyBy(lambda x: x).flat_map(LabelBudget(), type_info=LABELED_SAMPLE)
    training_input.print()

    
