# stream-ml: Stream-Based Continual Learning

**COMPSCI 532 – Systems for Data Science | Final Project**

Authors: Batuhan Guner · Nibedita Biswal · Skye Iley · William Cai

---

## Overview

This project builds a system that ingests a continuous data stream using **Apache Flink (PyFlink 1.18)**, performs **semi-supervised continual learning** on incoming data subject to a labeling budget, and emits inference results as an output stream.

The system is centred on three foundational systems concerns:

| Concern               | Implementation                                                       |
| --------------------- | -------------------------------------------------------------------- |
| **Concurrency**       | Flink operator model; single task-slot per operator at parallelism=1 |
| **Memory management** | Bounded `ListState` replay buffer with pluggable eviction policy     |
| **Scheduling**        | `ProcessingTimeTimer` inside `KeyedProcessFunction`                  |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│               Stream-Based Continual Learning Pipeline                  │
│                                                                         │
│  [1] Source Operator                                                    │
│      from_collection() → MNISTRecord                                   │
│      (configurable rate, numpy concept drift at drift_point)            │
│                              │                                          │
│                              ▼                                          │
│  [2] Inference & Labeling Operator     ◄──── BroadcastStream ───┐      │
│      KeyedBroadcastProcessFunction                               │      │
│       • main output  → InferencePrediction → sink               │      │
│       • side output  → LabeledSample                            │      │
│                              │                                   │      │
│                              ▼                                   │      │
│  [3] Training Operator                                           │      │
│      KeyedProcessFunction                                        │      │
│       • ListState   : replay buffer (FIFO or reservoir)         │      │
│       • ValueState  : training step counter + serialised model  │      │
│       • ProcessingTimeTimer → partial_fit → MLflow              │      │
│       • output: ModelUpdate ─────────────────────────────────── ┘      │
└─────────────────────────────────────────────────────────────────────────┘
```

### What the team implements directly

1. **Replay Buffer Eviction Policy** (`src/eviction/`) — FIFO and reservoir sampling, both implemented inside `KeyedProcessFunction` logic on top of `ListState`.

2. **Labeling Budget Token Bucket** (`src/active_learning/token_bucket.py`) — token counter in `ValueState`, replenished at K labels per N arrivals; modAL `UncertaintySampler` scores samples.

3. **Training Trigger Scheduler** (`src/operators/training.py`) — `ProcessingTimeTimer` fires at a configurable interval, draws a mini-batch from `ListState`, calls `SGDClassifier.partial_fit()`, and logs to MLflow.

---

## Project Structure

```
stream-ml/
├── main.py                          # CLI entry point
├── requirements.txt
├── setup.py
├── src/
│   ├── config.py                    # StreamMLConfig – all tuneable parameters
│   ├── data/
│   │   └── mnist_stream.py          # MNIST loading + concept-drift simulation
│   ├── operators/
│   │   ├── source.py                # MNISTSourceFunction (rate-limited)
│   │   ├── inference.py             # InferenceLabelingFunction
│   │   └── training.py              # TrainingFunction
│   ├── active_learning/
│   │   └── token_bucket.py          # modAL uncertainty + token bucket
│   ├── eviction/
│   │   ├── base.py                  # EvictionPolicy ABC
│   │   ├── fifo.py                  # FIFO eviction
│   │   └── reservoir.py             # Reservoir sampling eviction
│   ├── metrics/
│   │   └── logger.py               # MLflow metric helpers
│   └── pipeline.py                  # Main Flink job assembly
├── experiments/
│   ├── ablation_config.py           # Ablation sweep configurations
│   ├── run_ablation.py              # Run all ablation experiments
│   └── plot_results.py              # Plot MLflow results
└── tests/
    ├── test_eviction.py
    ├── test_token_bucket.py
    ├── test_mnist_stream.py
    └── test_pipeline_integration.py
```

---

## Setup

### Prerequisites

- **Python 3.9–3.12** — PyFlink has no wheels for Python 3.13 or 3.14. **Python 3.11 is recommended.**
- **Java 11** — required by PyFlink's embedded MiniCluster (`brew install openjdk@11`)

### Option A — pip (Python 3.11/3.12)

If you don't have Python 3.11:

```bash
brew install python@3.11
```

Create and activate the venv, then install:

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# apache-beam (a PyFlink runtime dep) uses an old setup.py that needs
# setuptools < 70 to resolve pkg_resources inside pip's build context.
pip install 'setuptools==68.2.2'
pip install 'apache-beam>=2.54.0,<=2.61.0' --no-build-isolation --prefer-binary
pip install -r requirements.txt
```

If Error:

```bash
pip install setuptools==69.5.1 wheel
pip install --no-build-isolation -r requirements.txt
```

### Option B — miniforge / conda (recommended on Apple Silicon)

conda-forge ships native arm64 binaries for PyFlink and apache-beam,
so no source compilation is required:

```bash
# One-time: install miniforge (skip if already installed)
brew install --cask miniforge

conda create -n stream-ml python=3.11 -y
conda activate stream-ml
conda install -c conda-forge apache-flink -y
pip install scikit-learn modAL-python mlflow matplotlib pandas pytest pytest-cov
```

### Verify installation

```bash
python -c "from pyflink.datastream import StreamExecutionEnvironment; print('PyFlink OK')"
python -c "from sklearn.linear_model import SGDClassifier; print('scikit-learn OK')"
python -c "import mlflow; print('MLflow OK')"
```

---

## Running the pipeline

```bash
# Default settings (checkpointing disabled for local finite runs)
python main.py

# Reservoir eviction with a smaller buffer and faster timer
python main.py --eviction reservoir --buffer-size 250 --timer 3000

# Tight labeling budget: 1 label per 20 arrivals
python main.py --tokens 1 --window 20

# Re-enable checkpointing explicitly if you want fault-tolerance experiments
python main.py --checkpoint-interval-ms 10000

# All options
python main.py --help
```

MNIST is downloaded automatically on the first run and cached in `mnist_cache/`.

---

## Viewing metrics (MLflow)

```bash
mlflow ui --backend-store-uri mlruns
# Open http://localhost:5000
```

Metrics logged per training step:

| Metric                | Logged by    | Description                                                       |
| --------------------- | ------------ | ----------------------------------------------------------------- |
| `accuracy`            | training op  | Mini-batch accuracy of the updated SGDClassifier                  |
| `buffer_size`         | training op  | Replay buffer occupancy                                           |
| `latency_p50`         | training op  | Median end-to-end inference latency (ms)                          |
| `latency_p99`         | training op  | 99th-percentile inference latency (ms)                            |
| `labels_consumed`     | training op  | Labeled samples per timer interval                                |
| `labeling_throughput` | training op  | Labeled samples per second (budget-sensitive)                     |
| `memory_mb`           | training op  | Process RSS memory in MiB (`resource.getrusage`)                  |
| `pipeline_throughput` | inference op | All MNISTRecords processed per second (sampled every 500 records) |

---

## Running ablation experiments

```bash
# Run all 10 ablation configurations
python experiments/run_ablation.py

# Run only eviction-policy ablations (indices 0 and 1)
python experiments/run_ablation.py --indices 0 1

# Plot results (after running ablations)
python experiments/plot_results.py --output experiments/plots
```

Ablation dimensions:

| Dimension       | Values                        |
| --------------- | ----------------------------- |
| Eviction policy | `fifo`, `reservoir`           |
| Buffer size     | 250, 500                      |
| Labeling budget | 1/10, 2/10, 1/20              |
| Training timer  | 3 000 ms, 5 000 ms, 10 000 ms |

---

## Running tests

```bash
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

Tests do NOT require a running Flink cluster or a network connection. The MNIST-stream tests use a small synthetic dataset.

---

## Delegation of work

| Student             | Ownership                                                                                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Nibedita Biswal** | `src/data/mnist_stream.py`, `src/operators/source.py` – Flink source operator, MNIST stream simulation, concept drift scheduling via numpy                                |
| **William Cai**     | `src/operators/inference.py` (inference path), `src/metrics/logger.py` – SGDClassifier.predict() integration, output sink, MLflow latency logging                         |
| **Skye Iley**       | `src/active_learning/labeling_budget.py`, `src/operators/inference.py` (labeling path) – modAL UncertaintySampler, ValueState token bucket, side output labeling pipeline |
| **Batuhan Guner**   | `src/operators/training.py`, `src/eviction/` – KeyedProcessFunction, ListState replay buffer, ProcessingTimeTimer, BroadcastStream weight update, both eviction policies  |

---

## Key timeline

| Milestone   | Due       | Deliverables                                                                |
| ----------- | --------- | --------------------------------------------------------------------------- |
| Mid-project | 4/15/2026 | All packages installed; source + inference + training operators implemented |
| Final       | 5/4/2026  | End-to-end Flink job; ablation experiments; final report + video            |
