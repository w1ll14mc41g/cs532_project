from pyflink.datastream import StreamExecutionEnvironment
from src.active_learning.labeling_budget import LabelBudget
from src.operators.training import TrainingFunction
from pyflink.common import Types, Row
from pyflink.datastream.state import MapStateDescriptor # Eksik import eklendi

def build_pipeline():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(1)

    # 1. ANA VERİ AKIŞI (Training Data)
    data = [
        Row(features=[0.1, 0.2], label=3, unused=False, uncertainty=0.7),
        Row(features=[0.3, 0.4], label=1, unused=False, uncertainty=0.9),
        Row(features=[0.5, 0.6], label=2, unused=False, uncertainty=0.2),
        Row(features=[0.7, 0.8], label=4, unused=False, uncertainty=0.8),
    ]

    type_info = Types.ROW_NAMED(
        ["features", "label", "unused", "uncertainty"],
        [Types.BASIC_ARRAY(Types.FLOAT()), Types.INT(), Types.BOOLEAN(), Types.FLOAT()]
    )

    stream = env.from_collection(data, type_info=type_info)
    labeled_stream = stream.key_by(lambda x: 0).process(LabelBudget())

    # 2. BROADCAST AKIŞI (Weight Updates)
    # Sözlük (dict) yerine Row kullanarak Java serileştirme hatasını önlüyoruz
    weight_data = [
        Row(version=1.1, coeffs=[0.1, 0.5]),
        Row(version=1.2, coeffs=[0.2, 0.4])
    ]
    
    # Broadcast verisinin tip şeması
    weight_type_info = Types.ROW_NAMED(
        ["version", "coeffs"],
        [Types.FLOAT(), Types.BASIC_ARRAY(Types.FLOAT())]
    )

    weight_stream = env.from_collection(
        weight_data, 
        type_info=weight_type_info
    )

    # Broadcast State için descriptor
    # NOT: operators/training.py içindeki weights_desc ile buradaki tip aynı olmalıdır!
    weights_desc = MapStateDescriptor(
        "model_weights", 
        Types.STRING(), 
        weight_type_info
    )

    # Akışı broadcast olarak işaretle
    broadcast_weights = weight_stream.broadcast(weights_desc)

    # 3. İKİ AKIŞI BİRLEŞTİRME (Connect)
    trained = labeled_stream \
        .key_by(lambda x: 0) \
        .connect(broadcast_weights) \
        .process(TrainingFunction())

    trained.print()
    return env

if __name__ == "__main__":
    env = build_pipeline()
    env.execute("Active Learning Training Pipeline with Broadcast")