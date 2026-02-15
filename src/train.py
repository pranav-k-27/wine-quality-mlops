"""
Model Training Module for Wine Quality Prediction

This module handles:
- Training baseline models (Random Forest, Logistic Regression)
- MLflow experiment tracking
- Logging parameters, metrics, and artifacts
- Model registration
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
import joblib
import os
import json
from datetime import datetime
from typing import Dict, Any, Optional

from preprocess import preprocess_data, get_data_hash


# Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "wine-quality-classification"
DATA_PATH = "data/winequality-red.csv"
MODEL_PATH = "models/model.pkl"


def setup_mlflow(tracking_uri: str = MLFLOW_TRACKING_URI, experiment_name: str = EXPERIMENT_NAME):
    """
    Setup MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking server URI
        experiment_name: Name of the experiment
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    print(f"✅ MLflow configured - URI: {tracking_uri}, Experiment: {experiment_name}")


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of metrics
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_score_weighted': f1_score(y_true, y_pred, average='weighted'),
        'f1_score_macro': f1_score(y_true, y_pred, average='macro'),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0)
    }


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = 10,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    random_state: int = 42
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees
        max_depth: Maximum depth of trees
        min_samples_split: Minimum samples to split a node
        min_samples_leaf: Minimum samples in a leaf
        random_state: Random seed
        
    Returns:
        Trained RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42
) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        C: Inverse regularization strength
        max_iter: Maximum iterations
        random_state: Random seed
        
    Returns:
        Trained LogisticRegression model
    """
    model = LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_and_log_model(
    model_type: str = "random_forest",
    data_path: str = DATA_PATH,
    **model_params
) -> str:
    """
    Train model and log everything to MLflow.
    
    Args:
        model_type: Type of model ('random_forest' or 'logistic_regression')
        data_path: Path to the dataset
        **model_params: Model-specific parameters
        
    Returns:
        MLflow run ID
    """
    # Setup MLflow
    setup_mlflow()
    
    # Preprocess data
    data = preprocess_data(data_path, save_scaler=True)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    data_hash = data['data_hash']
    feature_names = data['feature_names']
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        
        # Train model based on type
        if model_type == "random_forest":
            default_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': 42
            }
            params = {**default_params, **model_params}
            model = train_random_forest(X_train, y_train, **params)
            
        elif model_type == "logistic_regression":
            default_params = {
                'C': 1.0,
                'max_iter': 1000,
                'random_state': 42
            }
            params = {**default_params, **model_params}
            model = train_logistic_regression(X_train, y_train, **params)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        train_metrics = calculate_metrics(y_train, y_pred_train)
        test_metrics = calculate_metrics(y_test, y_pred_test)
        
        # Log parameters
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("data_hash", data_hash)
        mlflow.log_param("data_path", data_path)
        mlflow.log_param("train_samples", len(y_train))
        mlflow.log_param("test_samples", len(y_test))
        mlflow.log_param("n_features", len(feature_names))
        
        for param_name, param_value in params.items():
            mlflow.log_param(param_name, param_value)
        
        # Log metrics
        for metric_name, metric_value in test_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", metric_value)
        
        for metric_name, metric_value in train_metrics.items():
            mlflow.log_metric(f"train_{metric_name}", metric_value)
        
        # Log feature importance (for Random Forest)
        if model_type == "random_forest":
            feature_importance = dict(zip(feature_names, model.feature_importances_))
            mlflow.log_dict(feature_importance, "feature_importance.json")
            
            # Log top features
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for i, (feat, imp) in enumerate(sorted_features[:5]):
                mlflow.log_metric(f"top_{i+1}_feature_importance", imp)
        
        # Log classification report
        report = classification_report(y_test, y_pred_test, output_dict=True)
        mlflow.log_dict(report, "classification_report.json")
        
        # Log confusion matrix
        cm = confusion_matrix(y_test, y_pred_test)
        mlflow.log_dict({"confusion_matrix": cm.tolist()}, "confusion_matrix.json")
        
        # Log model
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name=None  # Don't auto-register, we'll do it manually
        )
        
        # Save model locally too
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH)
        
        # Get run ID
        run_id = mlflow.active_run().info.run_id
        
        print(f"\n{'='*60}")
        print(f"✅ Training Complete!")
        print(f"{'='*60}")
        print(f"Model Type: {model_type}")
        print(f"Run ID: {run_id}")
        print(f"\n📊 Test Metrics:")
        for metric_name, metric_value in test_metrics.items():
            print(f"   - {metric_name}: {metric_value:.4f}")
        print(f"{'='*60}\n")
        
        return run_id


def train_multiple_models(data_path: str = DATA_PATH) -> Dict[str, str]:
    """
    Train multiple models for comparison.
    
    Args:
        data_path: Path to the dataset
        
    Returns:
        Dictionary of model types to run IDs
    """
    results = {}
    
    # Random Forest with default params
    print("\n🌲 Training Random Forest (baseline)...")
    results['random_forest_baseline'] = train_and_log_model(
        model_type="random_forest",
        data_path=data_path,
        n_estimators=100,
        max_depth=10
    )
    
    # Random Forest with more trees
    print("\n🌲 Training Random Forest (more trees)...")
    results['random_forest_large'] = train_and_log_model(
        model_type="random_forest",
        data_path=data_path,
        n_estimators=200,
        max_depth=15
    )
    
    # Logistic Regression
    print("\n📈 Training Logistic Regression...")
    results['logistic_regression'] = train_and_log_model(
        model_type="logistic_regression",
        data_path=data_path,
        C=1.0
    )
    
    return results


def register_best_model(run_id: str, model_name: str = "wine-quality-model") -> str:
    """
    Register a model in MLflow Model Registry.
    
    Args:
        run_id: MLflow run ID containing the model
        model_name: Name for the registered model
        
    Returns:
        Model version string
    """
    from mlflow.tracking import MlflowClient
    
    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"
    
    # Create registered model if it doesn't exist
    try:
        client.create_registered_model(model_name)
        print(f"✅ Created registered model: {model_name}")
    except Exception:
        print(f"ℹ️ Registered model '{model_name}' already exists")
    
    # Register model version
    mv = client.create_model_version(
        name=model_name,
        source=model_uri,
        run_id=run_id
    )
    
    print(f"✅ Registered model version: {mv.version}")
    
    # Transition to Staging
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Staging"
    )
    print(f"✅ Model transitioned to Staging")
    
    return mv.version


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Wine Quality Model")
    parser.add_argument("--model-type", type=str, default="random_forest",
                        choices=["random_forest", "logistic_regression"],
                        help="Type of model to train")
    parser.add_argument("--data-path", type=str, default=DATA_PATH,
                        help="Path to the dataset")
    parser.add_argument("--register", action="store_true",
                        help="Register the model after training")
    parser.add_argument("--train-all", action="store_true",
                        help="Train multiple models for comparison")
    
    args = parser.parse_args()
    
    if args.train_all:
        results = train_multiple_models(args.data_path)
        print("\n📊 All models trained:")
        for model_name, run_id in results.items():
            print(f"   - {model_name}: {run_id}")
    else:
        run_id = train_and_log_model(
            model_type=args.model_type,
            data_path=args.data_path
        )
        
        if args.register:
            register_best_model(run_id)
