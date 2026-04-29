
import sys
from pathlib import Path

sys.path.append("../src")

import os
__file__ = os.path.abspath(__file__)

import pytest
import numpy as np

import src.config as config
from src.lib.incrementingKey import CreateIncrementalKey
from src.active_learning.labeling_budget import LabelBudget
from pyflink.common import Configuration
from pyflink.datastream import StreamExecutionEnvironment, CheckpointingMode, CheckpointConfig
from src.data.mnist_stream import LabeledSample
from pyflink.common.typeinfo import Types
from dataclasses import asdict
from pyflink.datastream.state_backend import EmbeddedRocksDBStateBackend


import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

#setup code
@pytest.fixture
def LABELED_SAMPLE(): 
    return Types.ROW([Types.PRIMITIVE_ARRAY(Types.DOUBLE()),Types.INT(),Types.INT(),Types.DOUBLE(), Types.DOUBLE])

@pytest.fixture
def CONFIG(): 
    return config.StreamMLConfig()

@pytest.fixture
def sample_uncertain():
    return LabeledSample(np.array([1,2,3,4,5]), 1, -1, 0.7, 0.0)

@pytest.fixture
def sample_uncertain_2():
    return LabeledSample(np.array([-3,2.5,32,1007,0]), 6, -1, 0.99, 0.0)

@pytest.fixture
def sample_certain():
    return LabeledSample(np.array([1,2,3,4,5]), 1, -1, 0.1, 0.0)

@pytest.fixture
def sample_half():
    return LabeledSample(np.array([1,2,3,4,5]), 1, -1, 0.5, 0.0)


@pytest.fixture(scope = "function", autouse = True)
def env():
    config_settings = Configuration()
    config_settings.set_string("python.execution-mode", "thread")
    #config_settings.set_string('state.backend.type', 'forst')
    #path = str(Path("dump/").resolve().as_uri())
    """path = str(Path("dump/").resolve())
    #path = "file:\\\\"+path
    path = path.replace("\\", "/")
    #path = path[2:]
    #path = path[:10]+path[11:]
    uri_path = str(Path("dump/").resolve().as_uri())
    print(path+"/log")
    config_settings.set_string("state.backend.rocksdb.log.dir", path+"/log")
    config_settings.set_string("state.backend.rocksdb.log.max-file-size", "10MB")
    config_settings.set_string("state.backend.rocksdb.log.file-num", "10")
    config_settings.set_string("state.backend.rocksdb.memory.managed", "false")
    config_settings.set_string("state.backend.local-recovery", "true")
    config_settings.set_string("state.backend.rocksdb.localdir", path+"/rocksdb")
    config_settings.set_string("state.checkpoints.dir", uri_path+"/checkpoints")"""
    uri_path = str(Path("dump/").resolve().as_uri())
    config_settings.set_string("execution.checkpointing.dir", uri_path)
    config_settings.set_string("state.checkpoints.num-retained", "5")
    config_settings.set_string("state.backend.fs.memory-threshold", "10MB")
    config_settings.set_string("state.backend.incremental", "true")
    config_settings.set_string("python.executable", str(sys.executable))
    config_settings.set_string("python.pythonpath", str(sys.executable))
    environ = StreamExecutionEnvironment.get_execution_environment(config_settings)
    environ.set_parallelism(1)
    environ.enable_checkpointing(10000)
    environ.set_python_executable(str(sys.executable))
    checkpoint_configuration_settings = environ.get_checkpoint_config()
    checkpoint_configuration_settings.set_checkpointing_mode(CheckpointingMode.EXACTLY_ONCE)
    checkpoint_configuration_settings.set_min_pause_between_checkpoints(20000)
    
    yield environ
    #only runs after all the tests
    environ.close()

@pytest.mark.skip
def getNextResultDict(outputIterator):
    result = outputIterator.next()
    resultDict = asdict(result)
    resultDict['features'] = resultDict['features'].tolist()
    return resultDict


# test the input stream in correctly being created
def test_stream_creation(env, sample_uncertain, LABELED_SAMPLE, capsys):
    input_stream = env.from_collection([sample_uncertain])

    with input_stream.execute_and_collect("test name") as output:
        resultDict = getNextResultDict(output)
        expectedDict = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict['features'] = expectedDict['features'].tolist()
        assert resultDict == expectedDict
        with pytest.raises(StopIteration):
            output.next()
        """try:
            next = output.next()
            print("blah")
            print(next)
        except Exception as e:
            print("blahError")
            print(e)
            raise
        assert False"""


# tests the stream correctly passes through a single uncertain sample 
def test_stream_output(env, sample_uncertain, LABELED_SAMPLE, capsys):
    #input_stream = env.from_collection([sample_uncertain], type_info=LABELED_SAMPLE)
    #input_stream.key_by(lambda x: x).process(LabelBudget(), type_info=LABELED_SAMPLE).print()
    input_stream = env.from_collection([sample_uncertain])
    count = 0
    output_stream = input_stream.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        resultDict = getNextResultDict(output)
        expectedDict = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict['features'] = expectedDict['features'].tolist()
        assert resultDict == expectedDict
        with pytest.raises(StopIteration):
            output.next()
        

# tests the stream does not pass through a single certain (above the uncertainty threshold) sample
def test_blocks_single_certain(env, sample_certain, LABELED_SAMPLE, capsys):
    input_certain = env.from_collection([sample_certain])
    output_stream = input_certain.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        with pytest.raises(StopIteration):
            output.next()
    

# tests the stream does not pass through any certain samples if the stream contains multiple
def test_blocks_multiple_certain(env, sample_certain, LABELED_SAMPLE, capsys):
    input_mult_certain = env.from_collection([sample_certain, LabeledSample(np.array([0,0,0,4.5,5.3]), 3, -1, 0.2, 0.0), LabeledSample(np.array([-2.3, 79, 100005, 33.2, 99999999.0001]), 7, -1, 0.25, 0.0)])
    output_stream = input_mult_certain.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        with pytest.raises(StopIteration):
            output.next()

# tests the stream correctly filters between certain and uncertain data within a window
def test_filters_by_uncertainty(env, sample_uncertain, sample_certain, LABELED_SAMPLE, capsys):
    input_mixed = env.from_collection(
        [sample_certain, sample_certain, sample_uncertain, sample_certain, sample_certain, 
         sample_certain, sample_certain, sample_certain, sample_certain, sample_certain]
        )
    output_stream = input_mixed.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        resultDict = getNextResultDict(output)
        expectedDict = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict['features'] = expectedDict['features'].tolist()
        assert resultDict == expectedDict
        with pytest.raises(StopIteration):
            output.next()
    

# tests the stream correctly filters between certain and uncertain data over multiple windows 
def test_filter_mult_windows(env, sample_uncertain, sample_certain, LABELED_SAMPLE, capsys):
    input_mixed_2_windows = env.from_collection(
        [sample_certain, sample_certain, sample_uncertain, sample_certain, sample_certain, 
         sample_certain, sample_certain, sample_certain, sample_certain, sample_certain,
         sample_certain, sample_certain, sample_certain, sample_certain, sample_certain,
         sample_certain, sample_certain, sample_certain, sample_certain, sample_uncertain] 
        ).uid("input_stream")
    output_stream = input_mixed_2_windows.key_by(lambda x: 0).process(LabelBudget(config=CONFIG)).uid("output_stream")
    with output_stream.execute_and_collect("test name") as output:
        resultDict = getNextResultDict(output)
        expectedDict = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict['features'] = expectedDict['features'].tolist()
        assert resultDict == expectedDict
        resultDict = getNextResultDict(output)
        assert resultDict == expectedDict
        with pytest.raises(StopIteration):
            output.next()

# tests the stream only allows uncertain samples to pass through according to the labeling budget
def test_budget(env, sample_uncertain, LABELED_SAMPLE, capsys):
    input_stream = env.from_collection(
        [sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,
         sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain]
        )
    output_stream = input_stream.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        resultDict = getNextResultDict(output)
        expectedDict = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict['features'] = expectedDict['features'].tolist()
        assert resultDict == expectedDict
        with pytest.raises(StopIteration):
            output.next()

# tests the stream only allows uncertain samples to pass through according to the labeling budget, over multiple windows
def test_budget_mult_windows(env, sample_uncertain, LABELED_SAMPLE, capsys):
    input_stream = env.from_collection(
        [sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,
         sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,
         sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,
         sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,
         sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,
         sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain,sample_uncertain]
        )
    output_stream = input_stream.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        resultDict = getNextResultDict(output)
        expectedDict = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict['features'] = expectedDict['features'].tolist()
        assert resultDict == expectedDict
        resultDict = getNextResultDict(output)
        assert resultDict == expectedDict
        resultDict = getNextResultDict(output)
        assert resultDict == expectedDict
        with pytest.raises(StopIteration):
            output.next()

# tests the stream does not allow values with uncertainty equal to the uncertainty threshold to pass through
def test_threshold_edge_behavior(env, sample_half, LABELED_SAMPLE, capsys):
    input_stream = env.from_collection([sample_half])
    output_stream = input_stream.key_by(lambda x: x).process(LabelBudget(config=CONFIG))
    with output_stream.execute_and_collect("test name") as output:
        with pytest.raises(StopIteration):
            output.next()

# end-to-end test on a multi-window mixed-certainty stream that has more uncertain data than the budget for some windows
def test_e2e(env, sample_uncertain, sample_uncertain_2, sample_half, sample_certain, LABELED_SAMPLE, capsys):
    input_stream = env.from_collection(
        [sample_uncertain, sample_certain, sample_uncertain, sample_uncertain, sample_certain, 
         sample_certain, sample_certain, sample_certain, sample_certain, sample_uncertain, 
         sample_half, sample_certain, sample_half, sample_certain, sample_half, 
         sample_certain, sample_certain, sample_certain, sample_certain, sample_certain, 
         sample_certain, sample_half, sample_certain, sample_certain, sample_certain, 
         sample_certain, sample_certain, sample_uncertain_2, sample_half, sample_uncertain]
        )
    output_stream = input_stream.key_by(lambda x: 0).process(LabelBudget(config=CONFIG))
    output_stream.print()
    result = list(output_stream.execute_and_collect())
    print(result)
    with output_stream.execute_and_collect("test name") as output:
        results_list = list(output)
        results = []
        for r in results_list:
            dictResult = asdict(r)
            dictResult['features'] = dictResult['features'].tolist()
            results.append(asdict(r))
        print(results)
        expectedDict1 = asdict(LabeledSample(features=np.array([1, 2, 3, 4, 5]), true_label=1, arrival_idx=-1, uncertainty_score=0.7, source_time_ms=0.0))
        expectedDict1['features'] = expectedDict1['features'].tolist()
        expectedDict2 = asdict(LabeledSample(np.array([-3,2.5,32,1007,0]), 6, -1, 0.99, 0.0))
        expectedDict2['features'] = expectedDict2['features'].tolist()
        expecteds = [expectedDict1, expectedDict2]
        assert len(results) == 2
        for result in results:
            assert result in expecteds
        with pytest.raises(StopIteration):
            output.next()

if __name__ == "__main__":
    config_settings = Configuration()
    config_settings.set_string("python.execution-mode", "thread")
    environ = StreamExecutionEnvironment.get_execution_environment(config_settings)
    test_stream_creation(environ, LabeledSample(np.array([1,2,3,4,5]), 1, -1, 0.7, 0.0), Types.ROW([Types.PRIMITIVE_ARRAY(Types.DOUBLE()),Types.INT(),Types.INT(),Types.DOUBLE(), Types.DOUBLE]), None)
    #environ.execute()