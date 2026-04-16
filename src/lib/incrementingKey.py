from pyflink.datastream.functions import KeyedProcessFunction
from pyflink.datastream import RuntimeContext
from pyflink.datastream.state import ValueStateDescriptor
from pyflink.common.typeinfo import Types

# note: I have no longer use of this for testing, but I am keeping it in case we need it in the future
# creates an incremental key on a stream. This is used for testing where keeping the order sequential is necessary. 
# the output is a tuple (key, input_value), and should be re-keyed using .keyby(lambda x: x[0])
# make sure any processing past that accounts for or removes the (key, value) tuple
class CreateIncrementalKey(KeyedProcessFunction):
    def __init__(self):
        # this is a ValueState counting the index for future key-ing
        self.count = None
    def open(self, runtime_context: RuntimeContext):
        # sets up the ValueState
        count_descriptor = ValueStateDescriptor("count", Types.INT())
        self.count = runtime_context.get_state(count_descriptor)

    def process_element(self, value, ctx):
        current_count = self.count.value()
        if current_count is None:
            current_count = 0
        new_count = current_count + 1
        self.count.update(new_count)

        yield new_count, value