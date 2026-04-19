# MLOps Pipeline

A structured guide to the eight stages of a production machine learning system, from raw data to live monitoring. Each step is implemented in [`scripts/train.py`](scripts/train.py).

---

## Table of Contents

1. [Data Ingestion](#step-1-data-ingestion)
2. [Data Validation](#step-2-data-validation)
3. [Data Preprocessing & Feature Engineering](#step-3-data-preprocessing--feature-engineering)
4. [Model Training](#step-4-model-training)
5. [Model Evaluation](#step-5-model-evaluation)
6. [Model Registration & Versioning](#step-6-model-registration--versioning)
7. [Model Deployment](#step-7-model-deployment)
8. [Monitoring & Feedback](#step-8-monitoring--feedback)

---

## Step 1: Data Ingestion

### What it is
Data ingestion is the entry point of any ML pipeline. It involves collecting raw data from one or more sources — relational databases, data warehouses, REST APIs, message queues (Kafka), or flat files (CSV, Parquet, JSON) — and moving it into a centralized storage layer where downstream steps can consume it reliably.

### Why it matters
Without a repeatable, versioned ingestion process, every experiment starts from a different data snapshot. This makes results impossible to reproduce and debugging extremely difficult. Treating datasets as first-class versioned artifacts (just like code) is a core MLOps principle.

### Key concerns
- **Reproducibility** — every training run must be traceable to an exact dataset snapshot.
- **Lineage** — you must be able to answer "where did this data come from and when?"
- **Scalability** — pipelines must handle growing data volumes without manual intervention.
- **Scheduling** — ingestion should be triggered automatically (time-based or event-based).

### Best Tools

| Tool | Purpose |
|---|---|
| **Apache Airflow** | DAG-based pipeline orchestration; widely adopted in enterprise |
| **Prefect** | Modern Python-native orchestration with dynamic workflows |
| **Dagster** | Asset-centric orchestration with built-in data lineage |
| **DVC** | Version datasets and models alongside Git; works with any cloud storage |
| **Delta Lake / Apache Iceberg** | ACID-compliant, versioned table formats on top of data lakes |

---

## Step 2: Data Validation

### What it is
Before any model sees data, the pipeline must verify that the data conforms to expected structure, ranges, and statistical properties. Data validation catches problems — schema mismatches, unexpected nulls, outliers, class imbalance shifts — before they silently corrupt a model.

### Why it matters
Data is often the least-controlled variable in an ML system. Upstream schema changes, sensor failures, or ETL bugs can introduce corrupted data that trains a model on the wrong signal. Catching these issues early (fail fast) is far cheaper than debugging a production model months later.

### Key concerns
- **Schema validation** — column names, data types, and cardinalities match expectations.
- **Statistical validation** — feature distributions match the reference (training) distribution.
- **Drift detection** — flag when incoming data has shifted significantly from past data.
- **Completeness** — no critical columns are entirely null or missing.

### Best Tools

| Tool | Purpose |
|---|---|
| **Great Expectations** | Declarative rule-based data quality checks; generates HTML reports |
| **Pandera** | Schema and statistical validation integrated directly into Pandas/PyArrow workflows |
| **Evidently AI** | Computes drift metrics between a reference dataset and current data |
| **TFDV** | TensorFlow Data Validation; suited for very large-scale TFRecord pipelines |

---

## Step 3: Data Preprocessing & Feature Engineering

### What it is
Raw data is rarely model-ready. Preprocessing transforms raw inputs into a clean, numeric representation the model can learn from. This includes handling missing values, scaling numeric features, encoding categorical variables, constructing new features, and splitting data into train/validation/test sets.

### Why it matters
The preprocessing logic applied at training time **must be identical** at inference time. If a scaler is fit on training data, the same fitted scaler must transform production inputs. Storing preprocessing as serialized pipeline artifacts (not ad hoc scripts) enforces this consistency.

### Key concerns
- **Training/serving skew** — preprocessing code that diverges between training and inference causes silent prediction errors.
- **Leakage** — never fit transformers on validation or test data.
- **Feature reuse** — teams often recompute the same features independently; a feature store solves this.
- **Artifact persistence** — save fitted scalers, encoders, and imputers as versioned artifacts.

### Best Tools

| Tool | Purpose |
|---|---|
| **scikit-learn Pipelines** | Compose and serialize preprocessing steps into a single reusable object |
| **Feast** | Open-source feature store for sharing batch and real-time features across teams |
| **Tecton** | Managed feature platform with point-in-time correct joins and low-latency serving |
| **pandas / Polars** | DataFrame manipulation; Polars is significantly faster for large datasets |

---

## Step 4: Model Training

### What it is
Model training is the process of optimizing model parameters by minimizing a loss function over the training dataset. In a PyTorch context this means defining the model architecture, selecting an optimizer (e.g. Adam, SGD), running a forward/backward pass loop, and logging metrics at each epoch.

### Why it matters
Training is the most compute-intensive step and the hardest to reproduce without proper experiment tracking. Every hyperparameter, random seed, dataset version, and metric must be logged so that any run can be understood, compared, and reproduced weeks or months later.

### Key concerns
- **Experiment tracking** — log hyperparameters, metrics, and artifacts for every run.
- **Reproducibility** — fix random seeds; log library versions and environment.
- **Scalability** — support distributed training (multi-GPU, multi-node) without rewriting training code.
- **Hyperparameter optimization** — automate the search over hyperparameter spaces rather than tuning manually.

### Best Tools

| Tool | Purpose |
|---|---|
| **PyTorch Lightning** | Removes training boilerplate; built-in multi-GPU, gradient clipping, checkpointing |
| **MLflow** | Open-source experiment tracking; logs parameters, metrics, and model artifacts |
| **Weights & Biases (W&B)** | Rich interactive dashboards, sweep-based hyperparameter search, team collaboration |
| **Optuna** | Bayesian and pruning-based hyperparameter optimization |
| **Ray Tune** | Distributed hyperparameter tuning that scales to large clusters |

---

## Step 5: Model Evaluation

### What it is
After training, the model is evaluated on the held-out test set using metrics that reflect real-world business value — not just training loss. This step also involves comparing the candidate model against the currently deployed production model (the "champion") to ensure the new version is actually better before it is promoted.

### Why it matters
A model that improves training loss but degrades on a key business metric (e.g. recall for fraud detection) is worse, not better. Evaluation enforces a quality gate: only models that clear a defined threshold on agreed metrics are allowed to proceed to registration and deployment.

### Key concerns
- **Metric alignment** — choose metrics that reflect business goals (F1, AUC-ROC, MAPE) not just accuracy.
- **Champion/challenger comparison** — always benchmark against the live production model.
- **Explainability** — understand which features drive predictions, especially in regulated domains.
- **Fairness & bias** — check for performance disparities across demographic subgroups.

### Best Tools

| Tool | Purpose |
|---|---|
| **MLflow** | Side-by-side run comparison; tag champion and challenger models |
| **Weights & Biases** | Visual metric comparison across dozens of experiments |
| **Deepchecks** | Automated suite of performance, integrity, and distribution checks |
| **SHAP** | Shapley-value-based feature importance; model-agnostic and highly interpretable |
| **LIME** | Local surrogate model explanations for individual predictions |

---

## Step 6: Model Registration & Versioning

### What it is
Once a model passes evaluation, it is serialized and registered in a **model registry** — a centralized catalog that stores model binaries alongside metadata: performance metrics, the dataset version used, the git commit SHA, hyperparameters, and a human-readable stage label (Staging, Production, Archived).

### Why it matters
A model registry provides the single source of truth for what is deployed and why. It enables safe rollbacks (revert to a previous version in minutes), audit trails for compliance, and clear promotion workflows that prevent untested models from reaching production.

### Key concerns
- **Metadata completeness** — every registered version must link back to the experiment run, dataset, and code commit that produced it.
- **Stage management** — define clear stage transitions: `None → Staging → Production → Archived`.
- **Access control** — production promotion should require review/approval in regulated environments.
- **Rollback capability** — re-deploying a previous version must be a one-command operation.

### Best Tools

| Tool | Purpose |
|---|---|
| **MLflow Model Registry** | Open-source; cloud-agnostic; integrates natively with MLflow tracking |
| **Hugging Face Hub** | De-facto registry for transformer, diffusion, and multimodal models |
| **AWS SageMaker Model Registry** | Fully managed registry with built-in approval workflows on AWS |
| **Vertex AI Model Registry** | Managed registry on GCP; integrates with Vertex AI Pipelines |

---

## Step 7: Model Deployment

### What it is
Deployment exposes the registered model as an inference service that applications can call. This can take the form of a **real-time REST endpoint** (for low-latency, single-record predictions), a **batch inference job** (for scoring large datasets offline), or an **edge deployment** (for on-device inference). The model is containerized, deployed to staging, smoke-tested, and then promoted to production via a CI/CD pipeline.

### Why it matters
A model that cannot be reliably served at scale provides no business value. Deployment engineering determines the latency, throughput, cost, and reliability of the ML system in production. A proper staging → production promotion process with automated smoke tests prevents broken models from reaching end users.

### Key concerns
- **Latency SLA** — define acceptable p50/p99 latency targets before choosing a serving framework.
- **Canary / blue-green releases** — route a small percentage of traffic to the new model before full rollout.
- **Autoscaling** — the serving infrastructure must scale with traffic without manual intervention.
- **Rollback** — a broken deployment must be reversible in under five minutes.
- **Input/output schema** — enforce and version the inference API contract.

### Best Tools

| Tool | Purpose |
|---|---|
| **BentoML** | Framework-agnostic model serving; packages model + dependencies into a container |
| **TorchServe** | PyTorch-native model server with multi-model support and REST/gRPC APIs |
| **Seldon Core** | Kubernetes-native serving with A/B testing and explainability built in |
| **FastAPI** | Lightweight custom inference API for when full serving frameworks are overkill |
| **KServe** | Cloud-agnostic Kubernetes inference platform; supports canary and shadow deployments |
| **AWS SageMaker Endpoints** | Fully managed, auto-scaling endpoint hosting on AWS |

---

## Step 8: Monitoring & Feedback

### What it is
After deployment, the model must be continuously observed in production. Monitoring covers two dimensions: **infrastructure health** (latency, error rate, throughput) and **ML health** (data drift, concept drift, prediction distribution shift, and downstream business metric degradation). When a problem is detected, an automated alert or retraining trigger fires.

### Why it matters
Models degrade silently. Unlike a crashed service, a drifting model continues to return responses — they are just increasingly wrong. Without monitoring, model decay goes unnoticed until a business stakeholder reports degraded outcomes. Automated drift detection closes this gap and enables self-healing ML systems through automated retraining pipelines.

### Key concerns
- **Data drift** — the statistical distribution of incoming features has shifted from the training distribution.
- **Concept drift** — the relationship between features and the target label has changed (e.g. user behaviour shifted).
- **Prediction drift** — the distribution of model outputs has changed unexpectedly.
- **Business metric tracking** — monitor downstream KPIs (conversion rate, churn, fraud recall) not just model metrics.
- **Alerting & retraining triggers** — automated alerts when drift exceeds a threshold; automated pipeline re-runs when data quality recovers.

### Best Tools

| Tool | Purpose |
|---|---|
| **Evidently AI** | Open-source drift reports and dashboards; integrates with Grafana |
| **WhyLabs** | Managed ML observability platform; zero-code instrumentation |
| **Prometheus + Grafana** | Infrastructure and custom ML metric collection and visualization |
| **Arize AI** | Production ML observability with embedding drift and root-cause analysis |
| **Fiddler AI** | Explainability-first monitoring; suited for regulated industries (finance, healthcare) |

---

## Recommended End-to-End Stack (PyTorch Projects)

```
Data Versioning      →  DVC
Ingestion            →  Prefect or Airflow
Validation           →  Great Expectations + Pandera
Preprocessing        →  scikit-learn Pipelines + Feast
Training             →  PyTorch Lightning + MLflow
Evaluation           →  MLflow + SHAP
Registration         →  MLflow Model Registry
Deployment           →  TorchServe or BentoML + KServe
Monitoring           →  Evidently AI + Prometheus/Grafana
```

---

## Project Structure

```
.
├── README.md
├── dvc.yaml                        # DVC pipeline stages (ingest → validate → preprocess → train → evaluate)
├── params.yaml                     # All pipeline hyperparameters (single source of truth)
├── .dvcignore                      # Files DVC skips when hashing
├── gx/                             # Great Expectations project directory
│   ├── great_expectations.yml      # GX context configuration
│   └── expectations/               # Saved expectation suites (JSON)
├── configs/
│   ├── dvc_config.yaml             # DVC remote / path config
│   └── expectations.py             # Expectation Suite definitions (raw + processed)
├── dataset/
│   ├── raw/                        # Raw data — tracked by DVC, ignored by Git
│   └── processed/                  # Preprocessed data — tracked by DVC
├── experiments/
│   ├── models/                     # Serialised model checkpoints — tracked by DVC
│   ├── metrics/                    # JSON metric files — committed to Git
│   └── reports/
│       └── gx/                     # GX validation JSON reports (one per suite run)
└── scripts/
    ├── data_ingestion.py           # Step 1 — ingest raw data
    ├── validate.py                 # Step 2 — Great Expectations validation
    ├── train.py                    # Step 4 — model training scaffold
    ├── eval.py                     # Step 5 — model evaluation
    └── setup_env.sh                # AWS S3 + GitHub one-time setup
```

---

## DVC — Data Version Control

DVC tracks large files (datasets, models) outside Git while keeping lightweight
`.dvc` pointer files inside Git. Every experiment is fully reproducible because
the exact data version is pinned in version control.

### One-time setup

```bash
# 1. Install dependencies
pip install "dvc[s3]"

# 2. Configure AWS S3 remote (interactive)
bash scripts/setup_env.sh

# 3. Initialise DVC remote in the project
dvc remote add -d s3remote s3://<your-bucket>/dvc-store
dvc remote modify s3remote region eu-west-2
git add .dvc/config && git commit -m "chore: configure DVC S3 remote"
```

### Daily workflow

```bash
# Ingest data from a local path
python scripts/data_ingestion.py --local /path/to/data

# Ingest from an HTTPS URL
python scripts/data_ingestion.py --url https://example.com/dataset.zip

# Ingest from S3
python scripts/data_ingestion.py --s3 s3://source-bucket/prefix

# Push data to the DVC remote (S3)
dvc push

# Pull data on a new machine or after a fresh clone
dvc pull
```

### Running the full pipeline

```bash
# Run all stages defined in dvc.yaml (only re-runs stages whose inputs changed)
dvc repro

# Check pipeline status
dvc status

# Compare metrics between the current run and the last commit
dvc metrics diff

# Show parameter changes
dvc params diff
```

### Reproducing an experiment from a past commit

```bash
git checkout <commit-sha>
dvc checkout          # restores the dataset / model matching that commit
dvc repro             # re-runs the pipeline with those exact inputs
```

---

## Great Expectations — Data Validation

Great Expectations (GX) validates data at two points in the pipeline:
- **After ingestion** (`validate_raw`) — catches schema errors and missing values before preprocessing
- **After preprocessing** (`validate_processed`) — checks normalisation, split integrity, and no null leakage

Both stages exit with code `1` on failure, which **blocks the DVC pipeline** from continuing.

### One-time setup

```bash
pip install great-expectations

# Register expectation suites into the GX context
python configs/expectations.py
```

### Run validation manually

```bash
# Validate raw data
python scripts/validate.py --file dataset/raw/data.csv --suite raw_data_suite

# Validate processed data
python scripts/validate.py --file dataset/processed/data.parquet --suite processed_data_suite
```

Exit code `0` = all expectations passed. Exit code `1` = pipeline blocked.

### Customise expectations

Edit [configs/expectations.py](configs/expectations.py) — each suite is a Python function:

```python
# Add a new expectation to the raw suite
suite.add_expectation(
    gx.expectations.ExpectColumnValuesToBeBetween(
        column="age", min_value=0, max_value=120
    )
)

# Enforce a strict column list
suite.add_expectation(
    gx.expectations.ExpectTableColumnsToMatchSet(
        column_set=["id", "age", "label"],
        exact_match=True,
    )
)
```

Re-register after editing:
```bash
python configs/expectations.py
```

### Reports

Each run writes a JSON report to `experiments/reports/gx/`:

```
experiments/reports/gx/
├── raw_data_suite_report.json
└── processed_data_suite_report.json
```

```json
{
  "suite": "raw_data_suite",
  "file": "dataset/raw/data.csv",
  "success": true,
  "statistics": {
    "evaluated_expectations": 5,
    "successful_expectations": 5,
    "unsuccessful_expectations": 0
  },
  "results": [...]
}
```

### Pipeline flow with validation gates

```
ingest
  └─► validate_raw          ← fails here if data is corrupt/wrong schema
        └─► preprocess
              └─► validate_processed   ← fails here if preprocessing broke something
                    └─► train
                          └─► evaluate
```

---

## PyTorch Lightning — Model Training

PyTorch Lightning removes training boilerplate (loops, device management, gradient
clipping, checkpointing) and enforces a clean separation between research code
(what the model does) and engineering code (how training runs).

### Files

| File | Role |
|---|---|
| [src/model.py](src/model.py) | `Classifier` LightningModule — architecture, loss, optimiser, metrics |
| [src/datamodule.py](src/datamodule.py) | `MLOpsDataModule` — wraps train/val/test splits in DataLoaders |
| [scripts/train.py](scripts/train.py) | Trainer entry point — reads params, builds callbacks, runs fit + test |
| [scripts/preprocess.py](scripts/preprocess.py) | Cleans raw data, fits scaler, writes Parquet splits |

### Run training

```bash
# Preprocess first (if not done via dvc repro)
python scripts/preprocess.py

# Train
python scripts/train.py

# Or run the full pipeline end-to-end
dvc repro
```

### Key Trainer features configured

| Feature | Setting in params.yaml |
|---|---|
| Max epochs | `train.epochs` |
| Batch size | `train.batch_size` |
| Learning rate | `train.learning_rate` |
| Mixed precision (GPU) | `train.precision: "16-mixed"` |
| Early stopping | `train.early_stopping_patience` |
| LR scheduler | ReduceLROnPlateau on `val/loss` |
| Best checkpoint | Saved to `experiments/models/best-*.ckpt` |

### Tune hyperparameters

Edit [params.yaml](params.yaml) — DVC automatically detects the change and
re-runs only the `train` stage on the next `dvc repro`:

```yaml
train:
  epochs: 50
  batch_size: 64
  learning_rate: 3.0e-4

model:
  hidden_dims: [512, 256, 128]
  dropout: 0.4
```

### Swap the architecture

Replace `MLPClassifier` in [src/model.py](src/model.py) with any `nn.Module`:

```python
# Example: swap in a pretrained ResNet for image data
import torchvision.models as models

class Classifier(L.LightningModule):
    def __init__(self, num_classes, ...):
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Linear(512, num_classes)
```

### Outputs

```
experiments/
├── models/
│   ├── best-epoch=05-val_loss=0.1234.ckpt   ← best checkpoint
│   ├── last.ckpt                             ← last epoch
│   └── preprocessor.pkl                     ← fitted scaler + encoder
├── metrics/
│   └── train_metrics.json                   ← test acc / F1 / AUROC
└── logs/
    └── train/
        └── version_0/
            └── metrics.csv                  ← per-epoch loss + acc
```

---

## MLflow — Experiment Tracking & Model Registry

MLflow records every training run automatically via `MLFlowLogger` inside the
Lightning Trainer. The Model Registry provides staged promotion (Staging →
Production) with full metadata and rollback capability.

### Files

| File | Role |
|---|---|
| [scripts/train.py](scripts/train.py) | Logs params, per-epoch metrics, and artifacts to MLflow during training |
| [scripts/eval.py](scripts/eval.py) | Logs test metrics, confusion matrix, and ROC curve to a separate MLflow run |
| [scripts/mlflow_registry.py](scripts/mlflow_registry.py) | Finds best run, registers model, transitions stage |

### Configuration

Copy [.env.example](.env.example) to `.env` and set:

```bash
MLFLOW_TRACKING_URI=file://experiments/mlflow   # local file store (default)
# MLFLOW_TRACKING_URI=http://localhost:5000      # remote MLflow server
MLFLOW_EXPERIMENT_NAME=mlops-pipeline
MLFLOW_MODEL_NAME=mlops-classifier
```

### Launch the MLflow UI

```bash
mlflow ui --backend-store-uri experiments/mlflow
# Open http://localhost:5000
```

### What gets logged per training run

| Category | Logged items |
|---|---|
| **Parameters** | All entries from `params.yaml` (flattened, e.g. `train.learning_rate`) |
| **Metrics** | `train/loss`, `val/loss`, `val/acc` per epoch; `test.acc`, `test.f1`, `test.auroc` |
| **Artifacts** | Best `.ckpt`, `preprocessor.pkl`, `eval_metrics.json` |

### Compare runs

```bash
# In the UI — navigate to the experiment and select runs to compare

# On the CLI
mlflow runs list --experiment-name mlops-pipeline

# DVC metric diff (last commit vs current)
dvc metrics diff
```

### Register the best model

```bash
# Register as Staging (default)
python scripts/mlflow_registry.py

# List recent runs first
python scripts/mlflow_registry.py --list

# Promote a specific run straight to Production
python scripts/mlflow_registry.py --run-id <run_id> --stage Production

# Archive old Production and promote latest Staging
python scripts/mlflow_registry.py --stage Production
```

### Promotion workflow

```
Training run  ──►  (auto) logged to MLflow
                         │
                         ▼
              mlflow_registry.py --stage Staging
                         │
               review metrics / approve
                         │
                         ▼
              mlflow_registry.py --stage Production
                         │
                         ▼
              BentoML / TorchServe loads from registry
```

---

## BentoML — Model Deployment

BentoML packages the trained model and its preprocessor into a self-contained,
versioned service that can be served locally or containerised for production.
The preprocessor is bundled with the model weights so training/serving skew
is structurally impossible.

### Files

| File | Role |
|---|---|
| [scripts/export_model.py](scripts/export_model.py) | Loads best `.ckpt` + `preprocessor.pkl`, saves to BentoML model store |
| [src/service.py](src/service.py) | HTTP service with `/predict`, `/predict_proba`, `/health` endpoints |
| [bentofile.yaml](bentofile.yaml) | Build config — dependencies, Docker base image, entrypoint |
| [scripts/smoke_test.py](scripts/smoke_test.py) | Sends synthetic batch to running service, asserts response shape |

### Step-by-step deployment

```bash
# 1. Export the trained model to the BentoML model store
python scripts/export_model.py

# 2. Verify the model is registered
bentoml models list

# 3. Serve locally (hot-reload for development)
bentoml serve src/service.py --reload
#   → http://localhost:3000

# 4. Run smoke test against local server
python scripts/smoke_test.py

# 5. Build a self-contained Bento archive
bentoml build

# 6. Containerise
bentoml containerize mlops-classifier:latest

# 7. Run the Docker container
docker run -p 3000:3000 mlops-classifier:latest
```

### API reference

#### `POST /predict`

```json
// Request
{ "features": [[0.1, -0.3, 1.2, 0.0], [0.5, 0.2, -1.1, 0.8]] }

// Response
{
  "predictions":   [2, 0],
  "probabilities": [[0.05, 0.12, 0.83], [0.91, 0.06, 0.03]],
  "labels":        ["cat", "dog"]
}
```

#### `POST /predict_proba`
Returns a raw `n_samples × n_classes` probability matrix (numpy array).

#### `POST /health`
```json
{ "status": "ok", "model": "mlops_classifier:abc123", "metadata": {...} }
```

### Canary / blue-green releases

```bash
# Tag the new model as production in BentoML store
bentoml models tag mlops_classifier:latest production

# The service picks it up on next restart — no code change needed

# Roll back instantly by pointing to the previous tag
bentoml models tag mlops_classifier:<old-tag> production
```

### Full pipeline flow

```
ingest
  └─► validate_raw
        └─► preprocess
              └─► validate_processed
                    └─► train  (Lightning + MLflow)
                          └─► evaluate  (metrics + plots → MLflow)
                                └─► export  (BentoML model store)
                                      │
                              bentoml serve / containerize
                                      │
                               smoke_test.py  ← gates promotion
                                      │
                           [production traffic]
                                      │
                            monitor.py (Evidently)  ← scheduled / on-demand
                                      │
                         drift detected → retrain pipeline
```

---

## Evidently AI — Production Monitoring

Evidently AI compares the training distribution (reference) against every new
production batch (current) and generates HTML dashboards + JSON summaries.
Any threshold breach exits with code `1` so CI or an orchestrator can trigger
automatic retraining.

### Files

| File | Role |
|---|---|
| [scripts/monitor.py](scripts/monitor.py) | Runs drift + quality + performance reports; logs to MLflow; alerts on threshold breach |
| [scripts/simulate_drift.py](scripts/simulate_drift.py) | Generates synthetic production batches to test monitoring without real traffic |
| [configs/monitoring.yaml](configs/monitoring.yaml) | All alert thresholds — drift share, missing values, accuracy floor |

### Run monitoring

```bash
# 1. Generate a synthetic production batch (sudden drift for demo)
python scripts/simulate_drift.py --mode sudden --output dataset/production/batch.parquet

# 2. Run drift + quality checks
python scripts/monitor.py --current dataset/production/batch.parquet

# 3. Run with performance monitoring (when ground-truth labels are available)
python scripts/monitor.py --current dataset/production/batch.parquet --has-labels

# 4. Run as a DVC stage
dvc repro monitor
```

### Drift modes (simulator)

| Mode | What it does |
|---|---|
| `none` | Same distribution as training — all checks should pass |
| `gradual` | +0.5σ mean shift on all features — subtle drift, may or may not alert |
| `sudden` | +2σ shift on 50% of features — obvious drift, always alerts |

### Configuring thresholds

Edit [configs/monitoring.yaml](configs/monitoring.yaml):

```yaml
drift:
  feature_drift_share_threshold: 0.3   # alert if >30% of features drift
  stattest_threshold: 0.05             # p-value for KS / chi-square test

quality:
  missing_value_threshold: 0.05        # alert if >5% missing values
  min_row_count: 50                    # alert if batch has fewer than 50 rows

performance:
  min_accuracy: 0.70                   # alert if accuracy drops below 70%
  min_f1_macro: 0.65
```

### Outputs

```
experiments/reports/monitoring/
├── drift_report_<timestamp>.html        ← interactive Evidently dashboard
├── classification_report_<timestamp>.html
└── summary.json                         ← DVC-tracked machine-readable metrics
```

```json
{
  "drifted_features":    3,
  "total_features":      10,
  "drift_share":         0.3,
  "missing_value_share": 0.0,
  "current_row_count":   300,
  "timestamp":           "20260419T120000"
}
```

### Automated retraining loop

```bash
# Cron job or Airflow DAG — runs every 24 hours
python scripts/monitor.py --current dataset/production/latest.parquet
if [ $? -eq 1 ]; then
    echo "Drift detected — triggering retraining pipeline"
    dvc repro train evaluate export
fi
```
