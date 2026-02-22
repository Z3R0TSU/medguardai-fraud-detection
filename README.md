# MedGuardAI - Distributed Medicare Fraud Detection at Scale

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end machine learning pipeline for detecting healthcare fraud in Medicare Part B claims data. MedGuardAI implements a distributed ensemble model (XGBoost + LightGBM + Logistic Regression stacker) trained on approximately 8 million provider records under extreme class imbalance (0.04% fraud rate).

---

## Overview

Medicare fraud costs the US healthcare system billions of dollars annually. Detecting it is computationally non-trivial: fraudulent activity represents just 0.04% of all providers, meaning standard ML approaches fail entirely - a null classifier achieves 99.96% accuracy by predicting "legitimate" for every case while catching zero fraud.

MedGuardAI addresses this by combining distributed data engineering with a carefully designed evaluation framework:

- Processing CMS Medicare Part B data (2018-2023) with PySpark on GCP Dataproc
- Engineering peer-relative features (Z-scores, risk ratios) to detect anomalous billing patterns relative to specialty norms
- Training a distributed stacked ensemble using Dask, Optuna HPO, and MLflow tracking
- Designing a provider-stratified validation strategy to prevent temporal data leakage

---

## Results

The ensemble model was evaluated using 3-fold provider-stratified cross-validation on approximately 8 million provider records.

| Metric | Value | Interpretation |
|--------|-------|----------------|
| AUCPR | 0.0847 | ~212x lift over the random baseline (0.0004) |
| Recall (TPR) | 72.3% | Captures approximately 3 in 4 known fraud cases |
| Specificity (TNR) | 98.9% | Only ~1.1% of legitimate providers are flagged |
| F2-Score | 0.2156 | Recall weighted twice as heavily as precision |

**Operational impact at decision threshold 0.0004:**
- Approximately 2,315 fraud cases detected annually
- Estimated $2.3M in fraudulent claims identified per year
- ~350 alerts per day for investigation teams - a manageable cadence yielding roughly 9 confirmed fraud cases daily

---

## Key Design Decisions

These decisions separate a naive approach from one that actually works in production.

**Why F2-Score over F1?**
Catching fraud (recall) matters far more than precision in this domain. A missed fraudster continues billing fraudulently. A false alarm gets reviewed and cleared. F2-Score weights recall twice as heavily as precision, aligning the metric with operational reality.

**Why provider-stratified cross-validation over standard k-fold?**
Standard k-fold would allow the model to see a provider in training and then validate on a different year for the same provider - effectively memorizing provider identities across time rather than learning generalizable fraud patterns. Grouping splits strictly by provider NPI ensures the model learns billing behavior patterns, not provider fingerprints.

**Why threshold = 0.0004 instead of 0.5?**
Defaulting to a 0.5 decision threshold on a 0.04% positive class dataset yields near-zero recall - the model almost never fires. Aligning the decision threshold with the class prior (0.0004) is critical for any severely imbalanced classification problem. Full threshold analysis was conducted across the precision-recall curve to select the operationally optimal point.

**Why peer-relative Z-scores over raw billing amounts?**
A cardiologist billing $500k annually is not inherently suspicious. That same cardiologist billing 4 standard deviations above their specialty peer group is. Contextualizing features within specialty peer groups catches anomalies that absolute values miss entirely.

---

## Project Structure

```
medguardai-fraud-detection/
├── config/
│   └── pipeline_config.yaml      # Centralized pipeline configuration
├── src/
│   ├── data/
│   │   ├── ingest_cms_data.py    # CMS API data ingestion
│   │   ├── data_preprocessing.py # PySpark feature engineering
│   │   └── preprocess.sh         # Dataproc job submission
│   ├── models/
│   │   └── train.py              # Main training orchestrator
│   └── utils/
│       ├── data_loader.py        # Data loading utilities
│       ├── cv_splitter.py        # Provider-stratified CV
│       └── evaluation.py         # Metrics (AUCPR, F2, TPR, TNR)
├── training/
│   ├── Dockerfile                # Training container image
│   └── train.sh                  # Vertex AI job submission
├── mlflow-server/
│   ├── Dockerfile                # MLflow server container
│   └── deploy_mlflow_server.sh   # Cloud Run deployment script
└── requirements.txt
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Google Cloud SDK (`gcloud`)
- Docker (for Vertex AI training)
- GCP Project with enabled APIs (Vertex AI, Cloud Storage, BigQuery)

### Installation

```bash
git clone https://github.com/Z3R0TSU/medguardai-fraud-detection.git
cd medguardai-fraud-detection
pip install -r requirements.txt
```

### GCP Authentication

```bash
# Option A: User credentials
gcloud auth application-default login

# Option B: Service account
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account-key.json"
```

### Configuration

Edit `config/pipeline_config.yaml` to customize:

```yaml
data:
  gcs_bucket: "your-bucket-name"
  training_data_path: "gs://your-bucket/data_processed"

models:
  xgboost:
    n_trials: 20
    cv_folds: 5
  lightgbm:
    n_trials: 20
    cv_folds: 5

sampling:
  undersample_enabled: true
  undersample_ratio: 100  # 1:100 fraud-to-normal ratio
```

---

## Data Pipeline

### Data Sources

| Source | Description | Link |
|--------|-------------|------|
| CMS Part B by Provider & Service | Claims-level billing data (~9M rows/year) | [CMS Data](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider-and-service) |
| CMS Part B Summary by Provider | Provider-level aggregates (~1M rows/year) | [CMS Data](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider/data) |
| LEIE Exclusion List | OIG fraud ground-truth labels (~75K records) | [OIG LEIE](https://oig.hhs.gov/exclusions/exclusions_list.asp) |

### Preprocessing Workflow

```
Raw CMS Data -> PySpark Cleaning -> Aggregation -> Enrichment -> Feature Engineering -> Model-Ready Data
```

Key transformations:
1. PII removal - drop identifying columns on ingestion
2. Type casting - normalize currency and count fields across schema versions (2018-2023)
3. Provider aggregation - 6 statistics (min, max, mean, median, sum, std) per metric per provider-year
4. Z-score features - peer-relative comparisons within specialty groups
5. Risk ratios - billing inflation and service density interaction features
6. Fraud labeling - join with LEIE exclusion data using high-severity exclusion codes only

### Run Data Ingestion

```bash
# Ingest CMS data from API to GCS
python src/data/ingest_cms_data.py

# Run PySpark preprocessing on Dataproc
./src/data/preprocess.sh
```

---

## Model Training

### Architecture

```
Training Pipeline
-----------------
1. Data Load (Dask)          ->  8M rows distributed across workers
2. XGBoost HPO (Optuna)      ->  20 trials, 5-fold provider-stratified CV
3. LightGBM HPO (Optuna)     ->  20 trials, 5-fold provider-stratified CV
4. OOF Predictions           ->  Generate stacker training set
5. Stacker Training          ->  Logistic Regression meta-learner
6. Final Models              ->  Retrain on 100% of data
```

### Class Imbalance Strategy

```
Original distribution:   0.04% fraud  (1:2500 ratio)
Training distribution:   1.00% fraud  (1:100 undersampling, training folds only)
Validation distribution: 0.04% fraud  (untouched - reflects real-world prior)
scale_pos_weight search: [25-100] via Optuna
```

Undersampling is applied strictly to training folds. Validation folds remain at the original class distribution to ensure reported metrics reflect production performance.

### Run Training Locally

```bash
# Quick test on sampled data
python src/models/train.py \
    --n_rows_sample 100000 \
    --xgb_trials 5 \
    --lgbm_trials 5 \
    --cv_folds 3
```

### Run Training on Vertex AI

```bash
# Full distributed training
./training/train.sh

# Custom configuration
PRIMARY_MACHINE=n2-highmem-16 \
WORKER_COUNT=2 \
XGB_TRIALS=20 \
LGBM_TRIALS=20 \
CV_FOLDS=5 \
./training/train.sh
```

---

## Feature Engineering

### Peer-Relative Z-Scores

A high billing amount is not inherently suspicious. The same amount relative to a provider's specialty peer group is. Z-scores are calculated per specialty window:

```python
Z_score = (X - mean_specialty) / std_specialty
Ratio   = X / mean_specialty
```

Features created: `tot_srvcs_zscore`, `avg_mdcr_pymt_amt_zscore`, `tot_benes_zscore`, `avg_sbmtd_chrg_zscore`, and corresponding ratio features.

### Risk Ratios

Interaction features targeting known fraud schemes:

```python
billing_inflation = avg_submitted_charge / avg_medicare_payment  # upcoding signal
service_density   = total_services / total_beneficiaries          # churning signal
```

---

## MLflow Experiment Tracking

MLflow runs on Google Cloud Run with a PostgreSQL backend and GCS artifact storage.

```bash
# Deploy MLflow server
cd mlflow-server
./deploy_mlflow_server.sh
```

Tracked per experiment: HPO trial parameters and metrics, best hyperparameters, trained model artifacts (.bst, .joblib), feature importance rankings, and cross-validation fold results.

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| Data Processing | PySpark, Pandas, PyArrow |
| ML Frameworks | XGBoost, LightGBM, Scikit-learn |
| Distributed Compute | Dask, GCP Vertex AI, Dataproc Serverless |
| Hyperparameter Optimization | Optuna |
| Experiment Tracking | MLflow on Cloud Run |
| Cloud Storage | Google Cloud Storage, BigQuery |
| Containerization | Docker, Artifact Registry |

---

## Contributors

Built as a collaborative group project at Stony Brook University (Nov 2025).

| Contributor | Primary Focus |
|-------------|---------------|
| Naman Deep | Data Engineering - PySpark ingestion, cleaning, and provider aggregation pipeline |
| Dhairya Umrania | ML Engineering - Z-score features, undersampling strategy, stacking ensemble |
| Yaswanth Reddy Bhuma | Cloud & MLOps - Docker, Vertex AI provisioning, Dask cluster, MLflow |
| Srinivasa Phani Madhav Marupudi | Evaluation - Provider-stratified CV design, F2-score framework, threshold analysis |

---

## Future Work

Three areas identified for future iteration:

1. **Temporal split validation** - Train on 2018-2022, test on 2023 to explicitly measure concept drift over time
2. **Graph-based features** - Model provider networks using graph databases to detect collusive fraud rings sharing beneficiaries
3. **Explainability dashboard** - Streamlit application visualizing SHAP values per flagged provider to support investigator decision-making
