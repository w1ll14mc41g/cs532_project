"""
Continual Learning Sampling: modAL uncertainty sampling for labeling budget.

Owner: Skye Iley
Responsibility: modAL UncertaintySampler integration

Design
------
LabelBudget is implemented as a KeyedProcessFunction. This function will be called on a KeyedStream of LabeledSample objects.
It filters out LabeledSamples that do not meet the uncertainty threshold, as well as those that exceed the labeling budget for
the stream, and passes along those that do meet those criteria, which will be read by the learning system.

Type information
----------------
The LabelBudget constructor takes a StreamMLConfig object that allows the function to view configuration hyperparameters
that are relevant to the label budget.
This function will be called on a stream of LabeledSample objects, which may be Pickled or stored as a PyFlink-specific data type, 
but PyFlink will automatically unpickle/convert those when process_element is called.
The counters for the number labeled and window counter are regular python ints.
"""

from pyflink.datastream import StreamExecutionEnvironment, KeyedProcessFunction, RuntimeContext
from pyflink.datastream.state import ValueStateDescriptor
from pyflink.common.typeinfo import Types
from src.config import StreamMLConfig
from src.data.mnist_stream import LabeledSample

class LabelBudget(KeyedProcessFunction):

    def __init__(self, config: StreamMLConfig):
        # this is a ValueState counting the number of items left within the window
        self.window_counter = None
        self.labeled_counter = None
        self.config = config

    def open(self, runtime_context: RuntimeContext):
        # sets up the ValueStates
        remaining_descriptor = ValueStateDescriptor("Number of items remaining in the window", Types.INT())
        self.window_counter = runtime_context.get_state(remaining_descriptor)
        labeled_descriptor = ValueStateDescriptor("Number of items sent to the labeler", Types.INT())
        self.labeled_counter = runtime_context.get_state(labeled_descriptor)
    
    def process_element(self, value: LabeledSample, ctx):
        
        uncertainty_threshold = self.config.uncertainty_threshold
        
        # gets the current value of the counter
        current_win_count = self.window_counter.value()
        if current_win_count is None:
            current_win_count = self.config.window_size
        current_num_labeled = self.labeled_counter.value()
        if current_num_labeled is None:
            current_num_labeled = 0
        
        # decrements the window counter since we are seeing another value
        new_win_count = current_win_count - 1
        self.window_counter.update(new_win_count)

        if hasattr(value, 'uncertainty_score'):
            current_unc = value.uncertainty_score
        else:
            current_unc = value[3] 
        
        # -------------------------------
        # for the first tokens_per_window elements in the window that meet the uncertainty requirement, emit them, otherwise do nothing
        # (for example, with window_size 1, if the number remaining in the window is 9 after adding the first item, it will see 10-9 <= 1 and add it)
        if current_unc > uncertainty_threshold and current_num_labeled < self.config.tokens_per_window:
            self.labeled_counter.update(current_num_labeled + 1)
            yield value
        else:
            print(new_win_count, current_num_labeled, current_unc)
        # if there are no tokens left in the window after adding this one, we can reset the counters.
        if new_win_count <= 0:
            self.window_counter.clear()
            self.labeled_counter.clear()
# a special case version of the LabelBudget function used for when we have a key included with input in format (key, LabeledSample) 
# enforcing some form of ordering Currently unused, but including in case we need it
"""
class LabelBudgetOnKeyValuePair(KeyedProcessFunction):

    def __init__(self):
        # this is a ValueState counting the number of items left within the window
        self.window_counter = None
        self.num_sent = None

    def open(self, runtime_context: RuntimeContext):
        # sets up the ValueStates
        remaining_descriptor = ValueStateDescriptor("Number of items remaining in the window", Types.INT())
        self.window_counter = runtime_context.get_state(remaining_descriptor)
        labeled_descriptor = ValueStateDescriptor("Number of items sent to the labeler", Types.INT())
        self.labeled_counter = runtime_context.get_state(labeled_descriptor)
    
    def process_element(self, value, ctx):
        
        # Creating this variable here for testing/placeholder purposes. We should put this in config or define a way to calculate uncertainty threshold over sliding window
        # should this be min?
        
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

        if hasattr(value[1], 'uncertainty_score'):
            current_unc = value[1].uncertainty_score
        else:
            # If the data is formatted as a tuple, the uncertainty will be at index 3
            current_unc = value[1][3] 
        # -------------------------------

        # for the first tokens_per_window elements in the window that meet the uncertainty requirement, emit them, otherwise do nothing
        # (for example, with window_size 10 and 1 token per window, the number remaining in the window is 9 after adding the first item, it will see 10-9 <= 1 and add it)
        if current_unc > uncertainty_threshold and current_num_labeled < config.tokens_per_window:
            self.labeled_counter.update(current_num_labeled + 1)
            print(new_win_count, current_num_labeled+1, current_unc)
            yield value[1]
        else:
            print(new_win_count, current_num_labeled, current_unc)
        # if there are no tokens left in the window after adding this one, we can reset the counters.
        if new_win_count <= 0:
            self.window_counter.clear()
            self.labeled_counter.clear()
"""
# example use within the stream(s) -- outdated, leaving as reference for structure.
def run_example_stream_inference():
    
    # setting up the DataStream. This will be a stream of uncertainty values/arrays sent to the label budget manager for potentially being forwarded to the labeler.
    env = StreamExecutionEnvironment.get_execution_environment()
    uncertainty_stream = env.from_collection([[0.1,0.2],[0.3,0.4],[0.5,0.1],[0.2,0.3],[0.4,0.5]], type_info=Types.PRIMITIVE_ARRAY(Types.DOUBLE()))

    # this is the code that filters by the labeling budget to be sent to the labeler.
    # (key may not be necessary) Makes sure the stream of uncertainty values follows the labeling budget
    labeler_input = uncertainty_stream.keyBy(lambda _: 0).process(LabelBudget())
