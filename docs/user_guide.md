# MNIST PyTorch Classification Pipeline — Step-by-Step User Guide

This guide provides end-to-end instructions for setting up the environment, reproducing the DVC pipeline, configuring experiments with Hydra, tracking runs with Weights & Biases (W&B), running held-out test evaluations and latency benchmarks, generating publication-quality reports and cards, interacting with the Hugging Face Hub, and deploying the interactive Streamlit Docker Space.

---

## Table of Contents

1. [Environment Setup and Dependency Installation](#1-environment-setup-and-dependency-installation)
2. [Downloading and Preprocessing the MNIST Dataset](#2-downloading-and-preprocessing-the-mnist-dataset)
3. [Configuring and Running Model Training Using Hydra](#3-configuring-and-running-model-training-using-hydra)
4. [Tracking Experiments and Metrics with Weights & Biases](#4-tracking-experiments-and-metrics-with-weights--biases)
5. [Running Evaluation and Performance Benchmarks](#5-running-evaluation-and-performance-benchmarks)
6. [Generating Evaluation Reports and Visualizations](#6-generating-evaluation-reports-and-visualizations)
7. [Downloading the Trained Model from Hugging Face Hub and Running Inference](#7-downloading-the-trained-model-from-hugging-face-hub-and-running-inference)
8. [Uploading the Model, Model Card, and Artifacts to Hugging Face Hub](#8-uploading-the-model-model-card-and-artifacts-to-hugging-face-hub)
9. [Building and Deploying the Streamlit Demo as a Hugging Face Docker Space](#9-building-and-deploying-the-streamlit-demo-as-a-hugging-face-docker-space)
10. [Attaching Trained Model Checkpoints to GitHub Releases (Offline Distribution)](#10-attaching-trained-model-checkpoints-to-github-releases-offline-distribution)

---

## 1. Environment Setup and Dependency Installation

### Prerequisites

- **Python**: `3.10`, `3.11`, or `3.12`
- **Git**: `>= 2.30`
- **Docker** *(optional, for local Hugging Face Space container testing)*

### Step 1.1: Clone the Repository

```bash
git clone https://github.com/chrisjcc/mnist-lab.git
cd mnist-lab
```

### Step 1.2: Create an Isolated Environment and Install Dependencies

**Option A (Recommended — Conda)**:

```bash
conda create -n mnist-lab python=3.11 -y
conda activate mnist-lab
make install
```

**Option B (Python `venv`)**:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

> **Note**: The [`Makefile`](../Makefile) automatically detects an active Conda environment (`CONDA_PREFIX`) or a local `.venv` directory.
>
> **DVC Status**: DVC is already initialized in this repository (the `.dvc/` configuration directory and `.dvcignore` are tracked in Git). You do **not** need to run `dvc init` when cloning. Once `make install` finishes, you can immediately run `make dvc-repro` (or `dvc repro`).

What `make install` executes under the hood:

```bash
pip install --upgrade pip
pip install -e ".[all]"
```

For lightweight or targeted environments, modular install targets are available:
* `make install`: Full suite (training + development + UI)
* `make install-dev`: Testing and code quality tools only (`.[dev]`)
* `make install-training`: Core modeling, training loop, and W&B only (`.[training]`)
* `make install-ui`: Streamlit interactive demo dependencies only (`.[ui]`)

### Step 1.3: Configure Optional Environment Variables

Copy `.env.example` to `.env` if you plan to use online Weights & Biases logging or push artifacts to the Hugging Face Hub:

```bash
cp .env.example .env
```

Edit `.env` with your credentials (never committed to Git):

```dotenv
WANDB_API_KEY=your_wandb_api_key_here
WANDB_ENTITY=your_wandb_username_or_team
WANDB_PROJECT=mnist-classification
WANDB_MODE=disabled

HF_TOKEN=hf_your_read_write_token_here
HF_MODEL_REPO_ID=chrisjcc/mnist-cnn
HF_DATASET_REPO_ID=chrisjcc/mnist-dataset
HF_SPACE_REPO_ID=chrisjcc/mnist-streamlit-demo
```

### Step 1.4: Verify Installation with the Zero-Budget Smoke Gate

Verify that your PyTorch environment, Hydra schemas, and `MNISTConvNet` forward/backward passes work in under 1 second:

```bash
make smoke-eval
```

---

## 2. Downloading and Preprocessing the MNIST Dataset

The pipeline downloads the canonical 60,000 training and 10,000 test handwritten digit images via `torchvision.datasets.MNIST`, normalizes pixel intensities using training-split statistics ($\mu = 0.1307$, $\sigma = 0.3081$), and performs a **deterministic stratified split** (`seed = 42`, `val_fraction = 0.1`) to create:

- `data/processed/train.pt`: `54,000` training samples (`[54000, 1, 28, 28]`, `float32`)
- `data/processed/val.pt`: `6,000` class-balanced validation samples (`[6000, 1, 28, 28]`, `float32`)
- `data/processed/test.pt`: `10,000` held-out test samples (`[10000, 1, 28, 28]`, `float32`)
- `data/processed/split_metadata.json`: SHA-256 tensor checksums and per-class sample distributions (`0`–`9`)

### Running via Makefile

```bash
make data
```

### Running via Hydra CLI with Custom Overrides

```bash
python scripts/preprocess.py data.val_fraction=0.1 data.seed=42
```

### Running via DVC

```bash
dvc repro preprocess
```

---

## 3. Configuring and Running Model Training Using Hydra

All pipeline parameters are managed through composable Hydra YAML files in `configs/` bridged to `params.yaml` as the Single Source of Truth (SSoT):

```text
configs/
├── config.yaml              # Root composition defaults
├── data/mnist.yaml          # Batch size, normalization, split fraction
├── model/cnn.yaml           # Default CNN architecture (MNISTConvNet)
├── model/transformer.yaml   # Vision Transformer architecture (MNISTViT)
├── train/default.yaml       # Epochs, learning rate, optimizer, device, seed
├── evaluate/default.yaml    # Eval batch size, benchmark warmup/timed runs
├── wandb/default.yaml       # W&B mode, project, entity, tags
├── hf/default.yaml          # Hugging Face Hub repository IDs
└── experiment/baseline.yaml # MVE baseline preset
```

### Supported Model Architectures

The pipeline natively supports two distinct neural network model families configured via Hydra's `model` configuration group:

| Architecture | Hydra Target | PyTorch Class | Parameters | Typical Test Acc | P95 Latency ($B=1$) | Description |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Convolutional Neural Network** | `model=cnn` *(default)* | [`MNISTConvNet`](../src/mnist_pipeline/model.py) | `421,834` | **`99.04%`** | **`0.41 ms`** | 2-layer CNN (`[32, 64]` channels), $3\times 3$ kernels, ReLU, max pooling, dropout, 128-dim FC hidden layer. |
| **Vision Transformer** | `model=transformer` | [`MNISTViT`](../src/mnist_pipeline/model.py) | `540,170` | **`95.70%`** | **`0.90 ms`** | Pure ViT with $4\times 4$ patch projection (49 sequence tokens), learnable `[CLS]` token, 1D positional embeddings, 4 Transformer encoder blocks (4 heads, 128 embed dim, 2.0 MLP ratio), LayerNorm. |

#### Artifact Path Isolation Policy

To support running and comparing both architectures symmetrically without mixing or overwriting outputs, all output paths automatically isolate under `artifacts/models/`:
- `artifacts/models/mnist_cnn/`: `checkpoints/`, `evaluation/`, `benchmarks/`, `reports/`
- `artifacts/models/mnist_vit/`: `checkpoints/`, `evaluation/`, `benchmarks/`, `reports/`

---

### Step 3.1: Train Either Model Architecture

**Option A: Train the Baseline CNN (`MNISTConvNet`)**:

```bash
# Default training (5 epochs, Adam, lr=1e-3)
make train

# Explicit Hydra override equivalent:
make train ARGS="model=cnn"
# or
python scripts/train.py model=cnn
```

**Option B: Train the Vision Transformer (`MNISTViT`)**:

```bash
# Train Vision Transformer with default preset
make train ARGS="model=transformer"

# Or train with custom epochs and learning rate
make train ARGS="model=transformer train.epochs=15 train.lr=0.0005"
# or
python scripts/train.py model=transformer train.epochs=15 train.lr=0.0005
```

---

### Step 3.2: Evaluate, Benchmark & Compare Both Models

```bash
# 1. Evaluate and benchmark the CNN model
make evaluate ARGS="model=cnn"
make benchmark ARGS="model=cnn"

# 2. Evaluate and benchmark the Vision Transformer model
make evaluate ARGS="model=transformer"
make benchmark ARGS="model=transformer"

# 3. Generate consolidated head-to-head comparison report & plots
make compare-models
```

This updates [`docs/experiments/cnn_vs_transformer_study.md`](experiments/cnn_vs_transformer_study.md) and creates diagnostic comparison figures under `docs/experiments/plots/` (Accuracy vs. Latency Pareto curve, latency/throughput batch scaling, and per-class F1-score radar/bar charts).

---

### Step 3.3: Override Hyperparameters from the Command Line


Use `ARGS="..."` with `make train` or invoke `scripts/train.py` directly:

```bash
# Train for 10 epochs with AdamW and lr=5e-4
make train ARGS="train.epochs=10 train.optimizer=adamw train.lr=0.0005"

# Or invoke the Hydra script directly
python scripts/train.py +experiment=baseline train.device=auto
```

### Step 3.3: Inspecting Composed Hydra Configuration & SSoT Precedence

Hydra allows you to inspect the fully composed and resolved configuration tree directly from the command line using `--help`. Any CLI override (e.g. `train.lr=0.005`) replaces the dynamic `${param:...}` SSoT default from `params.yaml`:

```bash
python scripts/train.py train.lr=0.005 --help
```

Output:

```text
train is powered by Hydra.

== Configuration groups ==
Compose your configuration from those groups (group=option)

data: mnist
evaluate: default
experiment: baseline
hf: default
model: cnn
train: default
wandb: default


== Config ==
Override anything in the config (foo.bar=value)

data:
  raw_dir: data/raw
  processed_dir: data/processed
  download: true
  val_fraction: ${param:data.val_fraction, 0.1}
  mean: ${param:data.mean, 0.1307}
  std: ${param:data.std, 0.3081}
  batch_size: ${param:data.batch_size, 128}
  num_workers: 0
  pin_memory: false
  seed: ${param:data.seed, 42}
  allow_synthetic_fallback: false
  num_synthetic_train: 600
  num_synthetic_test: 100
model:
  name: mnist_cnn
  in_channels: ${param:model.in_channels, 1}
  conv_channels: ${param:model.conv_channels, [32, 64]}
  kernel_size: ${param:model.kernel_size, 3}
  dropout: ${param:model.dropout, 0.25}
  hidden_dim: ${param:model.hidden_dim, 128}
  num_classes: ${param:model.num_classes, 10}
train:
  epochs: ${param:train.epochs, 5}
  lr: 0.005
  weight_decay: ${param:train.weight_decay, 0.0}
  optimizer: ${param:train.optimizer, adam}
  seed: ${param:train.seed, 42}
  deterministic: ${param:train.deterministic, true}
  device: auto
  resume_from: null
  early_stopping_patience: null
  max_train_batches: null
  max_val_batches: null
evaluate:
  batch_size: ${param:evaluate.batch_size, 256}
  checkpoint_path: artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt
  benchmark_warmup_runs: ${param:evaluate.benchmark_warmup_runs, 10}
  benchmark_timed_runs: ${param:evaluate.benchmark_timed_runs, 50}
  benchmark_batch_sizes: ${param:evaluate.benchmark_batch_sizes, [1, 32, 128]}
  mve_min_val_accuracy: 0.985
  mve_min_test_accuracy: 0.985
  mve_min_macro_f1: 0.985
  mve_max_p95_latency_ms: 25.0
  mve_min_throughput_sps: 1000.0
wandb:
  enabled: true
  project: mnist-classification
  entity: null
  mode: disabled
  run_name: null
  tags:
  - mnist
  - cnn
  - baseline
  log_model: false
hf:
  repo_id: chrisjcc/mnist-cnn
  dataset_repo_id: chrisjcc/mnist-dataset
  revision: main
  private: false
  cache_dir: artifacts/hf_cache
  dry_run: false
  image_path: null
  sample_index: 0
paths:
  artifacts_dir: artifacts/models/mnist_cnn
  checkpoints_dir: artifacts/models/mnist_cnn/checkpoints
  evaluation_dir: artifacts/models/mnist_cnn/evaluation
  benchmarks_dir: artifacts/models/mnist_cnn/benchmarks
  reports_dir: artifacts/models/mnist_cnn/reports
  plots_dir: artifacts/models/mnist_cnn/reports/plots
  logs_dir: logs
  templates_dir: templates
  docs_dir: docs


Powered by Hydra (https://hydra.cc)
Use --hydra-help to view Hydra specific help
```

Notice that `train.lr` resolves to `0.005` (the CLI override), whereas non-overridden fields like `train.epochs: ${param:train.epochs, 5}` dynamically pull from `params.yaml`.

### Step 3.4: Resume Training from a Saved Checkpoint

```bash
make train ARGS="train.resume_from=artifacts/models/mnist_cnn/checkpoints/checkpoint_last.pt train.epochs=8"
```

### Step 3.5: Training with On-the-Fly Data Augmentation (`RandomAffine`) for Canvas Robustness

Even when a CNN achieves **~99% test set accuracy** on canonical MNIST, it can struggle on interactive freehand web canvas drawings (such as misclassifying **`7` as `5`**). To bridge the distribution shift between centered MNIST scans and human drawing variations, the pipeline provides configurable affine data augmentation using `torchvision.transforms.RandomAffine`.

#### How It Works: In-Memory / On-the-Fly vs. Offline Preprocessing

Data augmentation is handled **in memory, on the fly during training DataLoader iteration** (via `AugmentedTensorDataset`), rather than during offline data preprocessing (`make data`).

- **Why In-Memory is MLOps Best Practice**:
  1. **Dynamic Epoch Diversity**: Preprocessing and saving augmented images to disk creates a static dataset where each sample has only one fixed augmented state. With on-the-fly augmentation, every epoch generates a new random rotation, translation, and scale for each sample. Across 5–20 epochs, the network sees effectively infinite handwriting variations.
  2. **Storage Efficiency & DVC Purity**: Offline augmentation would expand dataset storage by $5\times$ to $10\times$ and invalidate deterministic DVC tracking hashes. In-memory augmentation keeps `data/processed/train.pt` compact (54k samples) and 100% reproducible.
  3. **Evaluation Purity**: Validation (`val.pt`) and held-out test (`test.pt`) partitions are **never augmented**. They remain completely deterministic to ensure rigorous, unbiased evaluation.
  4. **Background Value Preservation**: In normalized MNIST tensors, black background pixels have value `(0.0 - mean) / std = -0.4242`. The pipeline dynamically configures `RandomAffine(fill=...)` to fill newly exposed border pixels with `-0.4242`, preventing gray-border edge artifacts.

#### Configuration Schema (`params.yaml` & `configs/data/mnist.yaml`)

```yaml
data:
  augmentation:
    enabled: false          # Toggle on-the-fly RandomAffine augmentation
    degrees: 12.0           # Maximum random rotation angle in degrees ([-12, +12])
    translate: [0.12, 0.12] # Max horizontal and vertical translation fraction
    scale: [0.85, 1.15]     # Min and max scale factor range
```

#### Running Training with Data Augmentation

**Option A: Command-Line Hydra Overrides**:

```bash
# Enable data augmentation with default parameters
make train ARGS="data.augmentation.enabled=true"

# Or customize rotation, translation, and scale ranges
make train ARGS="data.augmentation.enabled=true data.augmentation.degrees=15.0 data.augmentation.translate=[0.15,0.15] data.augmentation.scale=[0.8,1.2]"
```

**Option B: Setting SSOT in `params.yaml`**:

In [`params.yaml`](../params.yaml), set:

```yaml
data:
  augmentation:
    enabled: true
    degrees: 12.0
    translate: [0.12, 0.12]
    scale: [0.85, 1.15]
```

Then run `make train` or full DVC reproduction:

```bash
make train
# or
make dvc-repro
```

### Generated Training Artifacts

Outputs are namespaced per architecture under `artifacts/models/<model_name>/` (default: `mnist_cnn`; for Vision Transformer via `model=transformer`: `mnist_vit`):

- `artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt`: Full PyTorch training state at highest validation accuracy
- `artifacts/models/mnist_cnn/checkpoints/checkpoint_last.pt`: Most recent epoch checkpoint
- `artifacts/models/mnist_cnn/checkpoints/model.safetensors` & `artifacts/models/mnist_cnn/checkpoints/config.json`: Hugging Face Hub-ready SafeTensors weights and architecture metadata
- `artifacts/models/mnist_cnn/reports/train_history.csv`: Epoch-by-epoch `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`, `lr`, and `epoch_time_sec`
- `artifacts/models/mnist_cnn/reports/environment.json`: Hardware, OS, Python, PyTorch, and seed provenance


---

## 4. Tracking Experiments and Metrics with Weights & Biases

The `ExperimentTracker` (`src/mnist_pipeline/tracker.py`) supports three operational modes controlled via `wandb.mode`:

1. **`disabled` (Default for local/CI reproducibility)**: No network calls or account required.
2. **`offline`**: Writes W&B event files locally to `./wandb/` for later synchronization (`wandb sync`).
3. **`online`**: Streams live epoch metrics, system telemetry, confusion matrices, and model checkpoints to your W&B dashboard.

### Running Training with Live W&B Tracking

```bash
export WANDB_API_KEY="your_api_key"
make train ARGS="wandb.mode=online wandb.project=mnist-classification wandb.run_name=mve-baseline-seed42"
```

### Running in Offline Mode and Syncing Later

```bash
make train ARGS="wandb.mode=offline"
wandb sync wandb/latest-run
```

### Step 4.2: Automated Hyperparameter Sweeps (Bayesian Optimization)

Weights & Biases sweeps explore hyperparameter configurations (learning rate, weight decay, optimizer, batch size, and dropout) using Bayesian optimization and Hyperband early stopping.

#### 1. Sweep Configuration (`sweeps/cnn_bayes.yaml`)

```yaml
name: mnist-cnn-bayes-sweep
project: mnist-classification
program: scripts/run_sweep_trial.py
command:
  - ${env}
  - ${interpreter}
  - ${program}
  - ${args}
method: bayes
metric:
  name: val/accuracy
  goal: maximize

early_terminate:
  type: hyperband
  min_iter: 3
  eta: 2

parameters:
  learning_rate:
    distribution: log_uniform_values
    min: 0.0001
    max: 0.01
  weight_decay:
    distribution: log_uniform_values
    min: 0.000001
    max: 0.001
  optimizer:
    values: [adam, adamw, sgd]
  dropout:
    distribution: uniform
    min: 0.1
    max: 0.5
  batch_size:
    values: [64, 128, 256]
```

#### 2. Launching a Sweep

The repository provides Bayesian sweep definitions for both architectures under [`sweeps/`](../sweeps/):
- **CNN Sweep**: [`sweeps/cnn_bayes.yaml`](../sweeps/cnn_bayes.yaml) (searches learning rate, weight decay, optimizer, batch size, and dropout).
- **Vision Transformer Sweep**: [`sweeps/transformer_bayes.yaml`](../sweeps/transformer_bayes.yaml) (searches attention depth, self-attention heads, embedding dimensions, MLP expansion ratio, learning rate, and attention dropout).

```bash
# 1. Initialize and execute 5 Bayesian sweep trials for CNN (default)
make sweep COUNT=5

# 2. Initialize and execute 5 Bayesian sweep trials for Vision Transformer (ViT)
make sweep SWEEP_CONFIG=sweeps/transformer_bayes.yaml COUNT=5

# 3. Fast local 1-epoch sweep trial smoke check (< 1s, always offline/disabled)
make sweep-smoke
```

#### How W&B Sweeps Interact with the SSoT Architecture

- `scripts/run_sweep_trial.py` receives parameters from `wandb agent` (or CLI arguments).
- Swept hyperparameters are dynamically formatted into Hydra overrides.
- Non-swept parameters (e.g. `model.kernel_size`, `model.hidden_dim`, `data.mean`, `data.std`) continue to pull directly from `params.yaml` (SSoT).
- **Active Run Attachment & Per-Epoch Tracking**: When launched by `wandb agent`, `ExperimentTracker` automatically attaches to the active W&B sweep run (preserving run ownership across `wandb >= 0.31`) and streams `train/loss`, `val/loss`, and `val/accuracy` epoch-by-epoch so Bayesian search and Hyperband early stopping receive live feedback.
- **Offline Smoke Isolation**: `make sweep-smoke` always runs with W&B disabled locally—even when `WANDB_MODE=online` is exported in `.env`—so smoke checks never pollute your remote W&B project.
- **Trial Isolation & Checkpoint Preservation**: Every completed trial's checkpoint is isolated in `artifacts/sweeps/<sweep_id>/<run_id>/checkpoint_best.pt` along with its training history, preventing subsequent trials from overwriting earlier candidates.
- **Local Sweep Ledger & Custom W&B Hosts**: Each trial appends its metrics, hyperparameters, and run/sweep URLs to `artifacts/sweeps/<sweep_id>/trials.json`. Sweep reports automatically preserve custom W&B hosts (e.g., CoreWeave Forge or `WANDB_APP_URL`) before falling back to `https://wandb.ai`.

#### 3. Sweep Report & Champion Promotion Quick Reference

```bash
# 1. Generate or refresh the local Markdown sweep report
make sweep-report [SWEEP_ID=<id>]

# 2. Promote champion model locally (updates checkpoint, params.yaml, test eval & model card)
make sweep-promote [SWEEP_ID=<id>]

# 3. Promote champion model and release directly to Hugging Face Hub
make sweep-publish-hf [SWEEP_ID=<id>] [DRY_RUN=true]
```

> **Tip**: If you run `make sweep-smoke` or `make test` after a real sweep, pass `SWEEP_ID=<id>` explicitly to `make sweep-report`, `make sweep-promote`, or `make sweep-publish-hf` so auto-resolution does not select `smoke_sweep`.

#### 4. Local Sweep Reporting

After or during a sweep, generate a Markdown leaderboard report detailing champion metrics, trial rankings, and hyperparameter sensitivity:

```bash
# Generate report for the most recent sweep automatically
make sweep-report

# Or generate for a specific sweep ID (e.g., c6dont3r)
make sweep-report SWEEP_ID=c6dont3r
```

Output:
- `artifacts/sweeps/<sweep_id>/sweep_report.md`
- `artifacts/reports/sweep_report.md` (mirrored canonical report)

#### 5. Extracting and Promoting the Champion Model to Production & Hugging Face

To extract the highest-performing model from a sweep, synchronize your pipeline's Single Source of Truth (`params.yaml`), run held-out test evaluation, update `docs/model_card.md`, and release to Hugging Face Hub:

```bash
# 1. Promote champion model locally into canonical Hydra paths (mnist_cnn or mnist_vit):
#    - Copies best checkpoint to artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt
#    - Copies training history to artifacts/models/mnist_cnn/reports/train_history.csv
#    - Exports artifacts/models/mnist_cnn/checkpoints/model.safetensors & config.json
#    - Updates params.yaml with champion hyperparameters (SSoT)
#    - Runs evaluate.py and benchmark.py on the promoted champion checkpoint
#    - Updates docs/model_card.md with winning model metrics
make sweep-promote SWEEP_ID=c6dont3r

# 2. Promote champion model and publish directly to Hugging Face Hub:
make sweep-publish-hf SWEEP_ID=c6dont3r

# 3. Test Hugging Face staging in dry-run mode without network requests:
make sweep-publish-hf SWEEP_ID=c6dont3r DRY_RUN=true
```

---

## 5. Running Evaluation and Performance Benchmarks

### Step 5.1: Held-Out Test Set Evaluation (`N = 10,000`)

Evaluate `artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt` (or `mnist_vit` with `ARGS="model=transformer"`) on the 10,000 held-out test images:

```bash
make evaluate
```

Outputs written to `artifacts/models/mnist_cnn/evaluation/`:
- `test_metrics.json`: Overall accuracy, cross-entropy loss, macro/weighted precision, recall, F1, and per-class (`0`–`9`) metrics.
- `classification_report.txt`: Formatted `scikit-learn` per-class report.
- `confusion_matrix.csv`: `10 × 10` ground-truth vs. predicted confusion matrix.

### Step 5.2: Inference Latency, Throughput & Footprint Benchmarking

Measure inference latency (`mean`, `std`, `p50`, `p95`, `p99` in milliseconds) and throughput (`samples/sec`) across batch sizes `[1, 32, 128]`:

```bash
make benchmark
```

Outputs written to `artifacts/models/mnist_cnn/benchmarks/benchmark_metrics.json`:
- Parameter count (`trainable_params`, `total_params`)
- Checkpoint size (`checkpoint_size_mb`, `safetensors_size_mb`)
- Per-batch-size latency percentiles and throughput

### Step 5.3: Verify Minimum Viable Experiment (MVE) Acceptance Gates

Adjudicate all 5 quantitative MVE acceptance gates automatically:

```bash
# Verify full baseline artifacts
make evaluate-mve

# Or run the fast self-contained synthetic CI smoke check
python scripts/run_mve_evaluation.py --smoke
```

---

## 6. Generating Evaluation Reports and Visualizations

This section details how empirical metrics, diagnostic plots, model/dataset cards, and hyperparameter sweep studies are generated and compiled across the pipeline.

### Step 6.1: Generate Baseline Diagnostic Figures, Report & Cards (`make report`)

Generate all diagnostic figures, the consolidated Markdown evaluation report, and the rendered Hugging Face Model and Dataset Cards from your latest local run:

```bash
make report
```

What `make report` executes (`scripts/generate_report.py` via `mnist_pipeline.reporting.generate_all_reports()`):
1. **`artifacts/models/mnist_cnn/reports/plots/loss_curve.png`**: Plots training vs. validation cross-entropy loss across epochs from `train_history.csv`.
2. **`artifacts/models/mnist_cnn/reports/plots/accuracy_curve.png`**: Plots training vs. validation accuracy (%) across epochs.
3. **`artifacts/models/mnist_cnn/reports/plots/confusion_matrix.png`**: Computes predictions on the 10,000 held-out test images and renders an annotated `10 × 10` confusion matrix heatmap.
4. **`artifacts/models/mnist_cnn/reports/plots/sample_predictions.png`**: Runs inference on 16 test digits and renders a `4 × 4` grid with predicted labels, softmax confidence scores, and ground-truth values.
5. **`artifacts/models/mnist_cnn/reports/evaluation_report.md`**: Assembles an executive summary, training progression table, test classification metrics table, CPU latency benchmark percentiles, and embeds all 4 diagnostic plots side-by-side.
6. **`docs/model_card.md` & `docs/dataset_card.md`**: Jinja2-rendered Hugging Face Hub cards populated dynamically with empirical parameters and test metrics.

### Step 6.2: Compile Hyperparameter Sweep Reports & Promote Champions

When optimizing hyperparameters with Weights & Biases Bayesian sweeps, dedicated targets compile trial ledgers into Markdown reports and promote champion candidates:

```bash
# 1. Compile or refresh the local Markdown sweep report from trial ledgers
make sweep-report SWEEP_ID=c6dont3r

# 2. Promote champion model locally (into canonical Hydra paths: mnist_cnn or mnist_vit):
#    - Copies winning checkpoint to artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt
#    - Copies training history to artifacts/models/mnist_cnn/reports/train_history.csv
#    - Exports artifacts/models/mnist_cnn/checkpoints/model.safetensors & config.json
#    - Updates params.yaml with winning hyperparameters (SSoT synchronization)
#    - Re-evaluates test metrics and re-runs latency benchmarks on the promoted champion
#    - Re-renders docs/model_card.md with winning empirical numbers
make sweep-promote SWEEP_ID=c6dont3r

# 3. Promote champion model and immediately release to Hugging Face Hub:
make sweep-publish-hf SWEEP_ID=c6dont3r

# 4. Dry-run staging without publishing to the network:
make sweep-publish-hf SWEEP_ID=c6dont3r DRY_RUN=true
```

### Step 6.3: Curated Experiment Studies & Figures for GitHub (`docs/experiments/`)

To preserve experimental findings for anyone browsing or cloning the repository—while keeping large binary weights off Git—completed studies, diagnostic figures, and summary metrics are curated under [`docs/experiments/`](experiments/):

| Study / Directory | Document / Path | Contents |
| :--- | :--- | :--- |
| **Baseline Study** | [`docs/experiments/mve_baseline_study.md`](experiments/mve_baseline_study.md) | Minimum Viable Experiment (MVE-001) deterministic baseline & 5/5 acceptance criteria gates |
| **Sweep Study** | [`docs/experiments/sweep_study.md`](experiments/sweep_study.md) | Bayesian sweep study (`c6dont3r`), 5-trial ranked leaderboard, champion metrics, and 5-epoch curves |
| **Baseline Figures** | [`docs/experiments/figures/`](experiments/figures/) | Baseline loss/accuracy curves, confusion matrix, and sample predictions |
| **Sweep Figures** | [`docs/experiments/figures/sweep/`](experiments/figures/sweep/) | Champion model 5-epoch loss/accuracy curves, confusion matrix, and sample predictions |
| **Metrics Catalog** | [`docs/experiments/metrics/`](experiments/metrics/) | Summary JSONs: `test_metrics.json`, `benchmark_metrics.json`, `sweep_c6dont3r_trials.json` |

### Step 6.4: Full End-to-End Pipeline Reproduction via DVC

To reproduce the entire computational DAG (`preprocess -> train -> evaluate -> benchmark -> report`) in a single deterministic command:

```bash
make dvc-repro
```

---

## 7. Downloading the Trained Model from Hugging Face Hub and Running Inference

The inference module (`src/mnist_pipeline/inference.py`) downloads `model.safetensors` and `config.json` from Hugging Face Hub (or falls back to your local `artifacts/models/mnist_*` directory when running offline). It automatically detects whether the target repository is a Convolutional Neural Network (`MNISTConvNet`) or a Vision Transformer (`MNISTViT`).

### Step 7.1: Run CLI Inference on a Held-Out Test Sample

```bash
# Inference with default CNN (chrisjcc/mnist-cnn)
make hf-infer ARGS="hf.sample_index=7"

# Inference with Vision Transformer (chrisjcc/mnist-vit)
make hf-infer ARGS="model=transformer hf.sample_index=7"
```

### Step 7.2: Run CLI Inference on a Custom Image File

```bash
make hf-infer ARGS="hf.image_path=path/to/handwritten_digit.png"
```

### Step 7.3: Python API Usage

```python
from PIL import Image
from mnist_pipeline.inference import load_inference_model, predict_pil_image

# 1. Load Convolutional Neural Network (CNN)
cnn_model, cnn_source = load_inference_model("chrisjcc/mnist-cnn", device="cpu")

# 2. Load Vision Transformer (ViT)
vit_model, vit_source = load_inference_model("chrisjcc/mnist-vit", device="cpu")

# Run inference on any handwritten digit image
image = Image.open("my_digit.png")
result = predict_pil_image(cnn_model, image, auto_invert=True)

print(f"Source: {cnn_source}")
print(f"Predicted Digit: {result.predicted_digit} ({result.confidence:.2%})")
print("Class Probabilities:", result.probabilities)
```

---

## 8. Uploading the Model, Model Card, and Artifacts to Hugging Face Hub

The pipeline supports publishing both **CNN** (`chrisjcc/mnist-cnn`) and **Vision Transformer** (`chrisjcc/mnist-vit`) architectures to dedicated model repositories on Hugging Face Hub. Each repository maintains its own weights (`model.safetensors`), Hydra metadata (`config.json`), and architecture-specific Model Card (`README.md`).

### Publishing Architecture & Workflow

```mermaid
flowchart TD
    subgraph Pipeline["Unified ML Pipeline (SSoT / Hydra / DVC)"]
        CNN_CFG["configs/model/cnn.yaml<br/>(hf_repo_id: chrisjcc/mnist-cnn)"]
        VIT_CFG["configs/model/transformer.yaml<br/>(hf_repo_id: chrisjcc/mnist-vit)"]
        HF_CFG["configs/hf/default.yaml<br/>repo_id: ${oc.select:model.hf_repo_id,...}"]
    end

    subgraph CLI["CLI & Makefile Targets"]
        PUB_CNN["make publish-hf-cards<br/>or make publish-hf-release"]
        PUB_VIT["make publish-hf-cards ARGS='model=transformer'<br/>or make publish-hf-release ARGS='model=transformer'"]
    end

    subgraph Hub["Hugging Face Hub"]
        REPO_CNN["chrisjcc/mnist-cnn<br/>- model.safetensors<br/>- config.json<br/>- README.md (CNN Card)"]
        REPO_VIT["chrisjcc/mnist-vit<br/>- model.safetensors<br/>- config.json<br/>- README.md (ViT Card)"]
    end

    CNN_CFG --> HF_CFG
    VIT_CFG --> HF_CFG
    PUB_CNN --> REPO_CNN
    PUB_VIT --> REPO_VIT
```

### Step 8.1: Dry-Run Staging (No Network Calls Required)

Verify that all release files (`model.safetensors`, `config.json`, `checkpoint_best.pt`, `README.md`, `test_metrics.json`, `benchmark_metrics.json`, and `plots/*.png`) stage cleanly:

```bash
# CNN release dry-run
make hf-upload ARGS="hf.dry_run=true"

# ViT release dry-run
make hf-upload ARGS="model=transformer hf.dry_run=true"
```

### Step 8.2: Render Cards Locally

Render architecture-specific Model and Dataset Cards locally without making Hub API calls:

```bash
# Render CNN model card (docs/model_card.md)
make hf-card

# Render Vision Transformer model card (docs/model_card.md)
make hf-card ARGS="model=transformer"
```

### Step 8.3: Publish Model & Dataset Cards to Hugging Face Hub

Ensure `HF_TOKEN` is exported in your environment with write permissions:

```bash
export HF_TOKEN="hf_your_write_token"

# 1. Publish CNN release to chrisjcc/mnist-cnn
make publish-hf-release

# 2. Publish Vision Transformer release to chrisjcc/mnist-vit
make publish-hf-release ARGS="model=transformer"
```

---

## 9. Building and Deploying the Streamlit Demo as a Hugging Face Docker Space

The interactive Streamlit application (`app/app.py`) provides a multi-model evaluation dashboard where end users can interactively benchmark both the **Convolutional Neural Network (`MNISTConvNet`)** and the **Vision Transformer (`MNISTViT`)**.

### Multi-Model Space Architecture

```mermaid
flowchart TD
    subgraph Space["Hugging Face Space (Docker Container: app/app.py)"]
        UI["Streamlit UI with Multi-Model Dropdown"]
        CACHE["Streamlit Resource Cache (@st.cache_resource)"]
        CNN_MEM["In-Memory MNISTConvNet (CNN)<br/>~421k params"]
        VIT_MEM["In-Memory MNISTViT (Transformer)<br/>~318k params"]
        
        UI -->|Selects Model| CACHE
        CACHE -->|Loads / Caches| CNN_MEM
        CACHE -->|Loads / Caches| VIT_MEM
    end

    subgraph Hub["Hugging Face Model Hub (Sibling Repositories)"]
        REPO_CNN["chrisjcc/mnist-cnn<br/>- model.safetensors<br/>- config.json<br/>- README.md (CNN Model Card)"]
        REPO_VIT["chrisjcc/mnist-vit<br/>- model.safetensors<br/>- config.json<br/>- README.md (ViT Model Card)"]
    end

    CNN_MEM -.->|Download on First Run / Cached| REPO_CNN
    VIT_MEM -.->|Download on First Run / Cached| REPO_VIT
```

### Key UI Features

1. **Model Architecture Selector**: A sidebar selectbox allows switching between:
   - **`CNN (Convolutional)`**: Points to `chrisjcc/mnist-cnn` (421k parameters, 2-block ConvNet + BatchNorm + Dropout).
   - **`ViT (Vision Transformer)`**: Points to `chrisjcc/mnist-vit` (318k parameters, 4-layer patch Transformer + self-attention).
   - **`Custom Model / Repo`**: Unlocks custom configuration for arbitrary Hugging Face repositories or local checkpoint paths.
2. **In-Memory Caching (`@st.cache_resource`)**: When a user toggles between architectures, previously loaded weights remain cached in memory, eliminating redundant Hub downloads and re-initialization latency.
3. **Active Model Badge**: Displays the active architecture name, total trainable parameters, and loaded source provenance (`hf_hub:...`, `local_checkpoint:...`, `local_safetensors:...`, or `untrained_fallback`).
4. **Interactive Input Modes**:
   - **✏️ Draw a Digit**: Freehand HTML5 canvas (`streamlit-drawable-canvas`).
   - **📤 Upload an Image**: Upload `PNG`/`JPG`/`JPEG` with automatic or manual polarity inversion.
   - **🧪 Test Set Gallery**: Explore 10,000 canonical MNIST test samples with ground-truth verification.

#### Multi-Model Selection Modes & Custom Repositories

The sidebar **Model Architecture** selectbox provides three operation modes:

| Mode | Target Repository | Default Fallback Checkpoint | Input Fields | Primary Use Case |
| :--- | :--- | :--- | :---: | :--- |
| **`CNN (Convolutional)`** | `chrisjcc/mnist-cnn` | `artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt` | Hidden | Standard inference using the trained 2-block ConvNet (~421k params). |
| **`ViT (Vision Transformer)`** | `chrisjcc/mnist-vit` | `artifacts/models/mnist_vit/checkpoints/checkpoint_best.pt` | Hidden | Comparative inference using the Vision Transformer (~318k params). |
| **`Custom Model / Repo`** | Configurable via text input | Configurable via text input | Visible | Developer escape hatch to test arbitrary checkpoints, sweep trials, or remote repos. |

When **`Custom Model / Repo`** is selected, two input fields are revealed:
1. **`Hugging Face Model Repo ID`**:
   - Points the inference loader to any public or private Hugging Face Model Hub repository (e.g. `your-username/mnist-vit-fine-tuned`).
   - Useful for evaluating experimental variants or third-party community models.
2. **`Local Checkpoint Path (fallback)`**:
   - Points to a local `.pt` checkpoint file or a directory containing `model.safetensors` on disk.
   - Useful for testing unpromoted trial checkpoints from hyperparameter sweeps (e.g. `artifacts/sweeps/<sweep_id>/<run_id>/checkpoint_best.pt`), testing in-progress training checkpoints (`checkpoint_last.pt`), or running the demo in air-gapped / offline environments.

### Step 9.1: Run the Streamlit App Locally

```bash
make app
```

Then open `http://localhost:8501` in your browser.

### Step 9.2: Build and Run the Hugging Face Space Docker Container Locally

```bash
# Build the Docker image
make docker-build

# Run the container on port 8501
make docker-run
```

Visit `http://localhost:8501` to interact with the containerized Space.

### Step 9.3: Automated CI/CD Deployment to Hugging Face Docker Spaces

The repository includes `.github/workflows/deploy-hf-demo.yml`, which automatically deploys the Space whenever changes to `app/**`, `src/mnist_pipeline/**`, `configs/**`, or `Dockerfile` are pushed to `main` (or when triggered manually via `workflow_dispatch`):

1. Create a new **Docker Space** on Hugging Face (`https://huggingface.co/new-space`, select **Docker** -> **Blank**).
2. In your GitHub repository (**Settings -> Secrets and variables -> Actions**), configure:
   - **Secret** `HF_TOKEN`: Your Hugging Face write token.
   - **Variable** `HF_SPACE_REPO`: Your Space repository ID (e.g., `chrisjcc/mnist-streamlit-demo`).
3. Push to `main` or trigger the **Deploy Demo to Hugging Face Spaces** workflow in the GitHub Actions tab. The workflow injects `.github/hf_space_readme.md` (configured with `sdk: docker` and `app_port: 8501`) as the Space's `README.md` and force-pushes the clean application bundle to `https://huggingface.co/spaces/<HF_SPACE_REPO>`.

---

## 10. Attaching Trained Model Checkpoints to GitHub Releases (Offline Distribution)

For enterprise clusters, air-gapped environments, or offline deployments without Hugging Face Hub access, trained model weights can be attached directly to GitHub Releases as binary release assets.

Because `/artifacts/` is ignored by Git to avoid repository bloat, release assets are uploaded to GitHub's release CDN via the **GitHub CLI (`gh`)** without touching `.git` history or slowing down `git clone`.

### Prerequisites

- **GitHub CLI**: Ensure `gh` is installed (`brew install gh` on macOS, or `sudo apt install gh` on Linux).
- **Authentication**: Authenticate with your GitHub account:
  ```bash
  gh auth login
  ```
- **Local Checkpoints**: Ensure model weights are generated in `artifacts/models/mnist_cnn/checkpoints/` via `make train` or promoted from a sweep via `make sweep-promote SWEEP_ID=<id>` (or `artifacts/models/mnist_vit/checkpoints/` for ViT).

---

### Step 10.1: Define the Release Tag & Upload Model Binaries

Set your target release tag as a shell variable (e.g., `RELEASE_TAG="v0.1.1"` or dynamically resolve the latest Git tag):

```bash
# 1. Define target release tag
RELEASE_TAG="v0.1.1"

# Or automatically select the latest local Git tag:
# RELEASE_TAG=$(git describe --tags --abbrev=0)

# 2. Upload model weights, configuration, and PyTorch checkpoint to the release
gh release upload "${RELEASE_TAG}" \
  artifacts/models/mnist_cnn/checkpoints/checkpoint_best.pt \
  artifacts/models/mnist_cnn/checkpoints/model.safetensors \
  artifacts/models/mnist_cnn/checkpoints/config.json \
  --clobber
```

> **Note on `--clobber`**: The `--clobber` flag ensures that if an asset with the same name already exists on that release, it is safely overwritten with the latest version.

---

### Step 10.2: Optional — Generate and Attach SHA-256 Checksums

To allow downstream users to verify file integrity after downloading:

```bash
# Generate SHA-256 checksums
(cd artifacts/models/mnist_cnn/checkpoints && sha256sum checkpoint_best.pt model.safetensors config.json > SHA256SUMS.txt)

# Upload checksum manifest to the release
gh release upload "${RELEASE_TAG}" artifacts/models/mnist_cnn/checkpoints/SHA256SUMS.txt --clobber
```

---

### Step 10.3: How Downstream Users Download Release Checkpoints

Once uploaded, anyone can download the weights without cloning the repository or authenticating with Hugging Face:

#### Option A: Direct Download via GitHub CLI

```bash
# Download all assets attached to the release into artifacts/models/mnist_cnn/checkpoints/
gh release download "${RELEASE_TAG}" --dir artifacts/models/mnist_cnn/checkpoints/
```

#### Option B: Direct Download via `curl` / `wget`

```bash
# Download inference SafeTensors and configuration directly from GitHub's CDN
curl -LO "https://github.com/chrisjcc/mnist-lab/releases/download/${RELEASE_TAG}/model.safetensors"
curl -LO "https://github.com/chrisjcc/mnist-lab/releases/download/${RELEASE_TAG}/config.json"
```

#### Option C: Web Browser
Navigate to `https://github.com/chrisjcc/mnist-lab/releases/tag/<RELEASE_TAG>` and click any file in the **Assets** list.

