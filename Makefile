# Wine Quality MLOps - Makefile
# Common commands for development and deployment

.PHONY: help setup install test lint train tune serve docker-build docker-run k8s-deploy clean

# Default target
help:
	@echo "Wine Quality MLOps - Available Commands"
	@echo "========================================"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  make setup        - Full project setup (venv, deps, data)"
	@echo "  make install      - Install dependencies only"
	@echo ""
	@echo "Development:"
	@echo "  make test         - Run unit tests"
	@echo "  make lint         - Run linting checks"
	@echo "  make format       - Format code with black"
	@echo ""
	@echo "ML Pipeline:"
	@echo "  make train        - Train baseline model"
	@echo "  make tune         - Run hyperparameter tuning"
	@echo "  make evaluate     - Evaluate trained model"
	@echo "  make mlflow       - Start MLflow UI"
	@echo ""
	@echo "Serving:"
	@echo "  make serve        - Start FastAPI server locally"
	@echo "  make docker-build - Build Docker image"
	@echo "  make docker-run   - Run Docker container"
	@echo "  make compose-up   - Start all services with docker-compose"
	@echo ""
	@echo "Deployment:"
	@echo "  make k8s-deploy   - Deploy to Kubernetes"
	@echo "  make k8s-status   - Check Kubernetes deployment status"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean        - Remove generated files"

# Variables
PYTHON := python3
VENV := venv
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
BLACK := $(VENV)/bin/black
FLAKE8 := $(VENV)/bin/flake8

# Setup
setup:
	@echo "Setting up project..."
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	mkdir -p data models metrics plots
	@echo "Downloading dataset..."
	curl -s -o data/winequality-red.csv "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv" || echo "Download manually if failed"
	@echo "Setup complete!"

install:
	$(PIP) install -r requirements.txt

# Testing
test:
	$(PYTEST) tests/ -v --cov=src --cov-report=term-missing

test-quick:
	$(PYTEST) tests/ -v -x

# Linting
lint:
	$(FLAKE8) src/ --count --select=E9,F63,F7,F82 --show-source --statistics
	$(FLAKE8) src/ --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics

format:
	$(BLACK) src/ tests/

# ML Pipeline
train:
	cd src && $(PYTHON) train.py --model-type random_forest --data-path ../data/winequality-red.csv

train-all:
	cd src && $(PYTHON) train.py --train-all --data-path ../data/winequality-red.csv

tune:
	cd src && $(PYTHON) tune.py --n-trials 50 --train-best

tune-quick:
	cd src && $(PYTHON) tune.py --n-trials 10

evaluate:
	cd src && $(PYTHON) evaluate.py --model-path ../models/model.pkl --data-path ../data/winequality-red.csv

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# DVC
dvc-init:
	dvc init
	dvc add data/winequality-red.csv

dvc-repro:
	dvc repro

# Serving
serve:
	cd src && uvicorn serve:app --reload --host 0.0.0.0 --port 8000

# Docker
docker-build:
	docker build -t wine-quality-model:latest .

docker-run:
	docker run -p 8000:8000 -v $(PWD)/models:/app/models wine-quality-model:latest

compose-up:
	docker-compose up -d

compose-down:
	docker-compose down

compose-logs:
	docker-compose logs -f

# Kubernetes
k8s-deploy:
	kubectl create namespace ml-production --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f kubernetes/deployment.yaml
	kubectl apply -f kubernetes/service.yaml

k8s-status:
	kubectl get pods -n ml-production
	kubectl get services -n ml-production

k8s-logs:
	kubectl logs -f -l app=wine-quality-model -n ml-production

k8s-delete:
	kubectl delete -f kubernetes/deployment.yaml
	kubectl delete -f kubernetes/service.yaml

# Cleanup
clean:
	rm -rf __pycache__ .pytest_cache .coverage htmlcov
	rm -rf src/__pycache__ tests/__pycache__
	rm -rf mlruns mlflow.db
	rm -rf models/*.pkl
	rm -rf metrics/*.json plots/*.png
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

clean-all: clean
	rm -rf $(VENV)
	rm -rf data/winequality-red.csv
