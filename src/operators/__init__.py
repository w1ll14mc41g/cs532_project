"""
Flink operator functions for the stream-ml pipeline.

Stages
------
source.py    : MNISTSourceFunction – rate-limited from_collection source.
inference.py : InferenceLabelingFunction – KeyedBroadcastProcessFunction.
training.py  : TrainingFunction – KeyedProcessFunction with ListState + timer.
"""
