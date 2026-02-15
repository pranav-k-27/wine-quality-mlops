"""
Model Evaluation Module

This module handles:
- Loading trained models
- Comprehensive evaluation metrics
- Generating evaluation reports
- Comparing models
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_auc_score
)
from typing import Dict, Any, Optional, List
import mlflow
from mlflow.tracking import MlflowClient

from preprocess import preprocess_data


def load_model(model_path: str = "models/model.pkl"):
    """
    Load a trained model from disk.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Loaded model
    """
    model = joblib.load(model_path)
    print(f"✅ Model loaded from {model_path}")
    return model


def load_scaler(scaler_path: str = "models/scaler.pkl"):
    """
    Load the fitted scaler from disk.
    
    Args:
        scaler_path: Path to the saved scaler
        
    Returns:
        Loaded scaler
    """
    scaler = joblib.load(scaler_path)
    print(f"✅ Scaler loaded from {scaler_path}")
    return scaler


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Comprehensive model evaluation.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        labels: Class labels for the report
        
    Returns:
        Dictionary with all evaluation metrics
    """
    # Predictions
    y_pred = model.predict(X_test)
    
    # Probabilities (if available)
    try:
        y_proba = model.predict_proba(X_test)
        has_proba = True
    except:
        y_proba = None
        has_proba = False
    
    # Basic metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
    }
    
    # Per-class metrics
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    metrics['classification_report'] = report
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    # ROC AUC (if multi-class, use OvR)
    if has_proba:
        try:
            if len(np.unique(y_test)) == 2:
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1])
            else:
                metrics['roc_auc_ovr'] = roc_auc_score(
                    y_test, y_proba, multi_class='ovr', average='weighted'
                )
        except:
            pass
    
    return metrics


def print_evaluation_report(metrics: Dict[str, Any]):
    """
    Print a formatted evaluation report.
    
    Args:
        metrics: Dictionary of evaluation metrics
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION REPORT")
    print("="*60)
    
    print("\n📊 Overall Metrics:")
    print(f"   Accuracy:           {metrics['accuracy']:.4f}")
    print(f"   F1 Score (weighted): {metrics['f1_weighted']:.4f}")
    print(f"   F1 Score (macro):    {metrics['f1_macro']:.4f}")
    print(f"   Precision:          {metrics['precision_weighted']:.4f}")
    print(f"   Recall:             {metrics['recall_weighted']:.4f}")
    
    if 'roc_auc' in metrics:
        print(f"   ROC AUC:            {metrics['roc_auc']:.4f}")
    elif 'roc_auc_ovr' in metrics:
        print(f"   ROC AUC (OvR):      {metrics['roc_auc_ovr']:.4f}")
    
    print("\n📈 Per-Class Performance:")
    report = metrics['classification_report']
    for class_label, class_metrics in report.items():
        if isinstance(class_metrics, dict) and 'precision' in class_metrics:
            print(f"   Class {class_label}:")
            print(f"      Precision: {class_metrics['precision']:.4f}")
            print(f"      Recall:    {class_metrics['recall']:.4f}")
            print(f"      F1:        {class_metrics['f1-score']:.4f}")
            print(f"      Support:   {class_metrics['support']}")
    
    print("\n📊 Confusion Matrix:")
    cm = np.array(metrics['confusion_matrix'])
    print(cm)
    
    print("\n" + "="*60)


def compare_models_from_mlflow(
    experiment_name: str = "wine-quality-classification",
    metric_name: str = "test_f1_score_weighted",
    top_n: int = 5
) -> pd.DataFrame:
    """
    Compare models from MLflow experiments.
    
    Args:
        experiment_name: Name of the MLflow experiment
        metric_name: Metric to compare
        top_n: Number of top models to show
        
    Returns:
        DataFrame with model comparisons
    """
    client = MlflowClient()
    
    # Get experiment
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"⚠️ Experiment '{experiment_name}' not found")
        return pd.DataFrame()
    
    # Get runs
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric_name} DESC"],
        max_results=top_n
    )
    
    # Build comparison DataFrame
    comparison_data = []
    for run in runs:
        run_data = {
            'run_id': run.info.run_id[:8],
            'model_type': run.data.params.get('model_type', 'N/A'),
            'accuracy': run.data.metrics.get('test_accuracy', 0),
            'f1_score': run.data.metrics.get('test_f1_score_weighted', 0),
            'precision': run.data.metrics.get('test_precision_weighted', 0),
            'recall': run.data.metrics.get('test_recall_weighted', 0),
        }
        
        # Add some hyperparameters
        for param in ['n_estimators', 'max_depth', 'C']:
            if param in run.data.params:
                run_data[param] = run.data.params[param]
        
        comparison_data.append(run_data)
    
    df = pd.DataFrame(comparison_data)
    return df


def save_evaluation_report(
    metrics: Dict[str, Any],
    output_path: str = "evaluation_report.json"
):
    """
    Save evaluation report to JSON file.
    
    Args:
        metrics: Dictionary of evaluation metrics
        output_path: Path to save the report
    """
    # Convert numpy arrays to lists for JSON serialization
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            serializable_metrics[key] = value.tolist()
        else:
            serializable_metrics[key] = value
    
    with open(output_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=2)
    
    print(f"✅ Evaluation report saved to {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Wine Quality Model")
    parser.add_argument("--model-path", type=str, default="models/model.pkl",
                        help="Path to the trained model")
    parser.add_argument("--data-path", type=str, default="data/winequality-red.csv",
                        help="Path to the dataset")
    parser.add_argument("--output", type=str, default="evaluation_report.json",
                        help="Path to save the evaluation report")
    parser.add_argument("--compare", action="store_true",
                        help="Compare models from MLflow")
    
    args = parser.parse_args()
    
    if args.compare:
        print("\n📊 Comparing models from MLflow...")
        comparison_df = compare_models_from_mlflow()
        if not comparison_df.empty:
            print("\nTop Models Comparison:")
            print(comparison_df.to_string(index=False))
    else:
        # Load model and data
        model = load_model(args.model_path)
        data = preprocess_data(args.data_path, save_scaler=False)
        
        # Evaluate
        metrics = evaluate_model(model, data['X_test'], data['y_test'])
        
        # Print report
        print_evaluation_report(metrics)
        
        # Save report
        save_evaluation_report(metrics, args.output)
