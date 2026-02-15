# 🍷 Wine Quality MLOps Pipeline

An end-to-end MLOps pipeline for predicting wine quality using machine learning, featuring experiment tracking, data versioning, CI/CD, Kubernetes deployment, and monitoring.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Components](#components)
- [Setup Guide](#setup-guide)
- [Usage](#usage)
- [Deployment](#deployment)
- [Monitoring](#monitoring)
- [Contributing](#contributing)

## Overview

This project demonstrates a complete MLOps workflow for a wine quality classification problem using the UCI Wine Quality Dataset. It includes:

- **Data Versioning** with DVC
- **Experiment Tracking** with MLflow
- **Hyperparameter Tuning** with Optuna
- **Pipeline Orchestration** with Airflow
- **CI/CD** with GitHub Actions
- **Containerization** with Docker
- **Deployment** on Kubernetes
- **Monitoring** with Prometheus & Grafana

## 📁 Project Structure

```
wine-quality-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml              # CI/CD pipeline
├── data/
│   └── winequality-red.csv     # Dataset (tracked by DVC)
├── kubernetes/
│   ├── deployment.yaml         # K8s deployment config
│   ├── service.yaml            # K8s service config
│   └── monitoring/
│       ├── prometheus-config.yaml
│       └── grafana-dashboard.json
├── models/
│   ├── model.pkl               # Trained model
│   └── scaler.pkl              # Fitted scaler
├── notebooks/
│   └── exploration.ipynb       # EDA notebooks
├── pipelines/
│   └── airflow_dag.py          # Airflow DAG definition
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Data preprocessing
│   ├── train.py                # Model training
│   ├── tune.py                 # Hyperparameter tuning
│   ├── evaluate.py             # Model evaluation
│   ├── serve.py                # FastAPI serving
│   └── predict.py              # Prediction utilities
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py
│   └── test_train.py
├── Dockerfile                  # Container definition
├── dvc.yaml                    # DVC pipeline
├── params.yaml                 # DVC parameters
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Docker (for containerization)
- kubectl (for Kubernetes deployment)
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/wine-quality-mlops.git
cd wine-quality-mlops

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download dataset
mkdir -p data
curl -o data/winequality-red.csv "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"

# Initialize DVC (if starting fresh)
dvc init
dvc add data/winequality-red.csv
git add data/winequality-red.csv.dvc .gitignore
git commit -m "Add dataset with DVC"
```

### Train a Model

```bash
# Train baseline model
cd src
python train.py --model-type random_forest

# Run hyperparameter tuning
python tune.py --n-trials 50 --train-best

# View MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db
# Open http://localhost:5000
```

### Run Tests

```bash
pytest tests/ -v --cov=src
```

## 🧩 Components

### Part 1: Data Versioning (DVC)

Track and version your datasets:

```bash
# Initialize DVC
dvc init

# Add data file
dvc add data/winequality-red.csv

# Configure remote storage
dvc remote add -d myremote s3://mybucket/dvc-storage

# Push data
dvc push

# Pull data
dvc pull
```

### Part 2: Experiment Tracking (MLflow)

All experiments are tracked automatically:

```python
# In train.py
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wine-quality")

with mlflow.start_run():
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", 0.85)
    mlflow.sklearn.log_model(model, "model")
```

View experiments:
```bash
mlflow ui
```

### Part 3: Hyperparameter Tuning (Optuna)

```bash
# Run tuning with 50 trials
python src/tune.py --n-trials 50

# Train best model
python src/tune.py --n-trials 50 --train-best --register
```

### Part 4: Pipeline Orchestration (Airflow)

Place `pipelines/airflow_dag.py` in your Airflow dags folder:

```bash
# Start Airflow (if using standalone)
airflow standalone

# Or with Docker Compose
docker-compose up -d
```

### Part 5: CI/CD (GitHub Actions)

The pipeline runs automatically on push to main:
- Runs tests
- Trains model
- Builds Docker image
- Deploys to Kubernetes

### Part 6: Kubernetes Deployment

```bash
# Create namespace
kubectl create namespace ml-production

# Deploy
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml

# Check status
kubectl get pods -n ml-production
kubectl get services -n ml-production

# Port forward for local testing
kubectl port-forward svc/wine-quality-service 8000:80 -n ml-production
```

### Part 7: Monitoring (Prometheus + Grafana)

Deploy monitoring stack:

```bash
# Deploy Prometheus
kubectl apply -f kubernetes/monitoring/prometheus-config.yaml

# Import Grafana dashboard
# Use kubernetes/monitoring/grafana-dashboard.json
```

## 📊 API Endpoints

Once deployed, the API provides:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |
| `/metrics` | GET | Prometheus metrics |
| `/model/info` | GET | Model information |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.7,
    "citric_acid": 0.0,
    "residual_sugar": 1.9,
    "chlorides": 0.076,
    "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4
  }'
```

### Response

```json
{
  "quality": 5,
  "confidence": 0.72,
  "probabilities": {"3": 0.01, "4": 0.05, "5": 0.72, "6": 0.18, "7": 0.03, "8": 0.01},
  "prediction_time_ms": 2.45
}
```

## 📈 Metrics

The model exposes Prometheus metrics:

- `wine_predictions_total` - Total predictions (by quality class)
- `wine_prediction_latency_seconds` - Prediction latency histogram
- `wine_prediction_errors_total` - Error count (by type)
- `wine_requests_in_progress` - Current in-flight requests

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow tracking server |
| `MODEL_PATH` | `models/model.pkl` | Path to trained model |
| `SCALER_PATH` | `models/scaler.pkl` | Path to scaler |
| `PORT` | `8000` | API server port |

### GitHub Secrets (for CI/CD)

- `DOCKER_USERNAME` - Docker Hub username
- `DOCKER_PASSWORD` - Docker Hub password/token
- `KUBE_CONFIG` - Base64 encoded kubeconfig
- `MLFLOW_TRACKING_URI` - MLflow server URL

## 📝 Deliverables Checklist

- [x] GitHub Repository with code
- [x] DVC tracked dataset
- [x] MLflow experiment tracking
- [x] Optuna hyperparameter tuning
- [x] Airflow pipeline DAG
- [x] GitHub Actions CI/CD
- [x] Dockerfile
- [x] Kubernetes manifests
- [x] Prometheus metrics
- [x] Grafana dashboard

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License.

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Happy MLOps! 🚀**
