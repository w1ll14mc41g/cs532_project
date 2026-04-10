"""
Continual Learning Sampling: modAL uncertainty sampling for labeling budget.

Owner: Skye Iley
Responsibility: modAL UncertaintySampler integration

Design
------
(example from source.py -- update when done)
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
from pyflink.datastream import StreamExecutionEnvironment, OutputTag, ProcessFunction, FlatMapFunction, RuntimeContext
from pyflink.datastream.state import ValueStateDescriptor
from pyflink.common.typeinfo import Types
from config import StreamMLConfig as config
from data.mnist_stream import MNISTRecord, LabeledSample

MNIST_RECORD = Types.ROW([Types.INT(),Types.PRIMITIVE_ARRAY(Types.DOUBLE()),Types.INT(),Types.BOOLEAN(),Types.DOUBLE()])
LABELED_SAMPLE = Types.ROW([Types.PRIMITIVE_ARRAY(Types.DOUBLE()),Types.INT(),Types.INT(),Types.DOUBLE(), Types.DOUBLE])

class LabelBudget(FlatMapFunction):

    def __init__(self):
        # this is a ValueState counting the number of items left within the window
        self.window_counter = None
        self.num_sent = None

    def open(self, runtime_context: RuntimeContext):
        # sets up the ValueStates
        descriptor = ValueStateDescriptor("Number of items remaining in the window", Types.INT())
        self.window_counter = runtime_context.get_state(descriptor)
        descriptor = ValueStateDescriptor("Number of items sent to the labeler", Types.INT())
        self.labeled_counter = runtime_context.get_state(descriptor)
    
    def flat_map(self, value: LabeledSample):
        
        # Creating this variable here for testing/placeholder purposes. We should put this in config or define a way to calculate uncertainty threshold over sliding window
        uncertainty_threshold = 0.5
        
        # gets the current value of the counter
        current_win_count = self.window_counter.value()
        if current_win_count is None:
            current_win_count = config.window_size
        current_num_labeled = self.labeled_counter.value()
        if current_num_labeled is None:
            current_num_labeled = 0
        
        # decrements the window counter since we are seeing another value
        new_win_count = current_win_count - 1
        self.window_counter.update(new_win_count)

        # for the first tokens_per_window elements in the window that meet the uncertainty requirement, emit them, otherwise do nothing
        # (for example, with window_size 1, if the number remaining in the window is 9 after adding the first item, it will see 10-9 <= 1 and add it)
        if value.uncertainty_score > uncertainty_threshold  and current_num_labeled <= config.tokens_per_window:
            self.labeled_counter.update(current_num_labeled + 1)
            yield value
        # if there are no tokens left in the window after adding this one, we can reset the counters.
        if new_win_count <= 0:
            self.window_counter.clear()
            self.labeled_counter.clear()


# example use within the stream(s)
def run_example_stream_labeling():
    
    # setting up the DataStream. This will be a stream of uncertainty values/arrays sent to the label budget manager for potentially being forwarded to the labeler.
    env = StreamExecutionEnvironment.get_execution_environment()
    # just an example to show the uncertainty score plus the other record info, this is using the wrong types for actual use
    uncertainty_stream = env.from_collection([[0.1,record1],[0.3,record2],[0.5,record3],[0.2,record4],[0.4,record5]], type_info=LABELED_SAMPLE)

    # this is the code that filters by the labeling budget to be sent to the training system/buffer.
    # (key may not be necessary) Makes sure the stream of uncertainty values follows the labeling budget
    training_input = uncertainty_stream.keyBy(lambda x: x).flat_map(LabelBudget(), type_info=LABELED_SAMPLE)
    training_input.print()