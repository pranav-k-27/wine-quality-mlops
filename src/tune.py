"""
Hyperparameter Tuning Module using Optuna

This module handles:
- Optuna-based hyperparameter optimization
- MLflow integration for logging all trials
- Finding the best model configuration
"""

import optuna
from optuna.integration.mlflow import MLflowCallback
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import os
from datetime import datetime
from typing import Dict, Any, Optional

from preprocess import preprocess_data, get_data_hash


# Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "wine-quality-optuna-tuning"
DATA_PATH = "data/winequality-red.csv"


def setup_mlflow():
    """Setup MLflow tracking for Optuna experiments."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"✅ MLflow configured for Optuna - Experiment: {EXPERIMENT_NAME}")


def create_objective(X_train, X_test, y_train, y_test, data_hash):
    """
    Create Optuna objective function with data closure.
    
    Args:
        X_train, X_test, y_train, y_test: Preprocessed data
        data_hash: Hash of the dataset
        
    Returns:
        Objective function for Optuna
    """
    def objective(trial):
        """Optuna objective function for Random Forest hyperparameter tuning."""
        
        # Hyperparameters to tune
        n_estimators = trial.suggest_int("n_estimators", 50, 300, step=25)
        max_depth = trial.suggest_int("max_depth", 3, 20)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        #max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
        #criterion = trial.suggest_categorical("criterion", ["gini", "entropy"])
        
        # Create and train model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Log additional metrics as user attributes
        trial.set_user_attr("accuracy", accuracy)
        trial.set_user_attr("data_hash", data_hash)
        
        # We optimize for F1 score
        return f1
    
    return objective


def run_optuna_optimization(
    data_path: str = DATA_PATH,
    n_trials: int = 50,
    timeout: Optional[int] = None,
    study_name: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run Optuna hyperparameter optimization with MLflow tracking.
    
    Args:
        data_path: Path to the dataset
        n_trials: Number of optimization trials
        timeout: Timeout in seconds (optional)
        study_name: Name for the Optuna study
        
    Returns:
        Dictionary with best parameters and trial info
    """
    # Setup MLflow
    setup_mlflow()
    
    # Preprocess data
    print("📊 Loading and preprocessing data...")
    data = preprocess_data(data_path, save_scaler=True)
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    data_hash = data['data_hash']
    
    # Create objective function
    objective = create_objective(X_train, X_test, y_train, y_test, data_hash)
    
    # Create study name if not provided
    if study_name is None:
        study_name = f"wine_quality_rf_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # MLflow callback for Optuna
    mlflow_callback = MLflowCallback(
        tracking_uri=MLFLOW_TRACKING_URI,
        metric_name="f1_score",
        create_experiment=False,
        mlflow_kwargs={
            "nested": True
        }
    )
    
    # Create and run study
    print(f"\n🔍 Starting Optuna optimization with {n_trials} trials...")
    print(f"   Study name: {study_name}")
    
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",  # Maximize F1 score
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10)
    )
    
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        callbacks=[mlflow_callback],
        show_progress_bar=True
    )
    
    # Get results
    best_trial = study.best_trial
    best_params = best_trial.params
    best_f1 = best_trial.value
    best_accuracy = best_trial.user_attrs.get("accuracy", 0)
    
    print(f"\n{'='*60}")
    print(f"✅ Optimization Complete!")
    print(f"{'='*60}")
    print(f"Best Trial: #{best_trial.number}")
    print(f"Best F1 Score: {best_f1:.4f}")
    print(f"Best Accuracy: {best_accuracy:.4f}")
    print(f"\n📊 Best Hyperparameters:")
    for param, value in best_params.items():
        print(f"   - {param}: {value}")
    print(f"{'='*60}\n")
    
    # Save best parameters
    results = {
        'best_params': best_params,
        'best_f1_score': best_f1,
        'best_accuracy': best_accuracy,
        'best_trial_number': best_trial.number,
        'total_trials': len(study.trials),
        'study_name': study_name,
        'data_hash': data_hash
    }
    
    return results, study


def train_best_model(best_params: Dict[str, Any], data_path: str = DATA_PATH) -> str:
    """
    Train a model with the best hyperparameters and log to MLflow.
    
    Args:
        best_params: Best hyperparameters from Optuna
        data_path: Path to the dataset
        
    Returns:
        MLflow run ID
    """
    from train import train_and_log_model
    
    print("\n🏆 Training final model with best hyperparameters...")
    
    run_id = train_and_log_model(
        model_type="random_forest",
        data_path=data_path,
        **best_params
    )
    
    return run_id


def plot_optimization_history(study: optuna.Study, save_path: str = "optimization_history.html"):
    """
    Create and save optimization visualization plots.
    
    Args:
        study: Completed Optuna study
        save_path: Path to save the HTML plot
    """
    try:
        from optuna.visualization import (
            plot_optimization_history,
            plot_param_importances,
            plot_parallel_coordinate
        )
        
        # Optimization history
        fig = plot_optimization_history(study)
        fig.write_html(save_path.replace(".html", "_history.html"))
        
        # Parameter importances
        fig = plot_param_importances(study)
        fig.write_html(save_path.replace(".html", "_importance.html"))
        
        # Parallel coordinate
        fig = plot_parallel_coordinate(study)
        fig.write_html(save_path.replace(".html", "_parallel.html"))
        
        print(f"✅ Visualization plots saved")
    except ImportError:
        print("⚠️ Install plotly for visualization: pip install plotly")
    except Exception as e:
        print(f"⚠️ Could not create visualizations: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Hyperparameter Tuning with Optuna")
    parser.add_argument("--data-path", type=str, default=DATA_PATH,
                        help="Path to the dataset")
    parser.add_argument("--n-trials", type=int, default=50,
                        help="Number of optimization trials")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Timeout in seconds")
    parser.add_argument("--train-best", action="store_true",
                        help="Train final model with best params")
    parser.add_argument("--register", action="store_true",
                        help="Register the best model")
    
    args = parser.parse_args()
    
    # Run optimization
    results, study = run_optuna_optimization(
        data_path=args.data_path,
        n_trials=args.n_trials,
        timeout=args.timeout
    )
    
    # Plot optimization history
    plot_optimization_history(study)
    
    # Train best model if requested
    if args.train_best:
        run_id = train_best_model(results['best_params'], args.data_path)
        
        if args.register:
            from train import register_best_model
            register_best_model(run_id)
    
    print("\n📈 To view results, run: mlflow ui")
