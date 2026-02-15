"""
Prediction Utility Module

This module provides:
- Command-line prediction interface
- Batch prediction from CSV
- Integration with MLflow model registry
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from typing import Dict, Any, Optional, List, Union
import mlflow
from mlflow.tracking import MlflowClient


def load_production_model(
    model_name: str = "wine-quality-model",
    stage: str = "Production"
) -> Any:
    """
    Load model from MLflow Model Registry.
    
    Args:
        model_name: Registered model name
        stage: Model stage (Staging, Production)
        
    Returns:
        Loaded model
    """
    model_uri = f"models:/{model_name}/{stage}"
    
    try:
        model = mlflow.sklearn.load_model(model_uri)
        print(f"✅ Loaded model: {model_name} ({stage})")
        return model
    except Exception as e:
        print(f"⚠️ Could not load from registry: {e}")
        print("   Falling back to local model...")
        return load_local_model()


def load_local_model(
    model_path: str = "models/model.pkl",
    scaler_path: str = "models/scaler.pkl"
) -> tuple:
    """
    Load model and scaler from local files.
    
    Args:
        model_path: Path to the model
        scaler_path: Path to the scaler
        
    Returns:
        Tuple of (model, scaler)
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print(f"✅ Loaded local model from {model_path}")
    return model, scaler


def predict_single(
    features: Dict[str, float],
    model: Any,
    scaler: Any
) -> Dict[str, Any]:
    """
    Make prediction for a single sample.
    
    Args:
        features: Dictionary of feature values
        model: Trained model
        scaler: Fitted scaler
        
    Returns:
        Dictionary with prediction results
    """
    # Expected feature order
    feature_order = [
        'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
        'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
        'pH', 'sulphates', 'alcohol'
    ]
    
    # Also accept underscored versions
    feature_mapping = {
        'fixed_acidity': 'fixed acidity',
        'volatile_acidity': 'volatile acidity',
        'citric_acid': 'citric acid',
        'residual_sugar': 'residual sugar',
        'free_sulfur_dioxide': 'free sulfur dioxide',
        'total_sulfur_dioxide': 'total sulfur dioxide',
    }
    
    # Normalize feature names
    normalized_features = {}
    for key, value in features.items():
        normalized_key = feature_mapping.get(key, key)
        normalized_features[normalized_key] = value
    
    # Create feature array in correct order
    feature_array = np.array([[normalized_features[f] for f in feature_order]])
    
    # Scale and predict
    scaled_features = scaler.transform(feature_array)
    prediction = model.predict(scaled_features)[0]
    probabilities = model.predict_proba(scaled_features)[0]
    
    # Get class probabilities
    classes = model.classes_
    prob_dict = {int(c): float(p) for c, p in zip(classes, probabilities)}
    
    return {
        'quality': int(prediction),
        'confidence': float(max(probabilities)),
        'probabilities': prob_dict
    }


def predict_batch(
    df: pd.DataFrame,
    model: Any,
    scaler: Any
) -> pd.DataFrame:
    """
    Make predictions for a batch of samples.
    
    Args:
        df: DataFrame with features
        model: Trained model
        scaler: Fitted scaler
        
    Returns:
        DataFrame with predictions
    """
    # Get feature columns (exclude 'quality' if present)
    feature_cols = [col for col in df.columns if col != 'quality']
    
    X = df[feature_cols].values
    X_scaled = scaler.transform(X)
    
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)
    confidences = np.max(probabilities, axis=1)
    
    result_df = df.copy()
    result_df['predicted_quality'] = predictions
    result_df['confidence'] = confidences
    
    return result_df


def predict_from_csv(
    input_path: str,
    output_path: str,
    model_path: str = "models/model.pkl",
    scaler_path: str = "models/scaler.pkl"
) -> pd.DataFrame:
    """
    Load CSV, make predictions, and save results.
    
    Args:
        input_path: Path to input CSV
        output_path: Path to save predictions
        model_path: Path to the model
        scaler_path: Path to the scaler
        
    Returns:
        DataFrame with predictions
    """
    # Load model and scaler
    model, scaler = load_local_model(model_path, scaler_path)
    
    # Load data
    df = pd.read_csv(input_path, sep=';')
    print(f"✅ Loaded {len(df)} samples from {input_path}")
    
    # Make predictions
    result_df = predict_batch(df, model, scaler)
    
    # Save results
    result_df.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to {output_path}")
    
    # Print summary
    print(f"\n📊 Prediction Summary:")
    print(f"   Total samples: {len(result_df)}")
    print(f"   Predicted quality distribution:")
    print(result_df['predicted_quality'].value_counts().sort_index().to_string())
    print(f"   Average confidence: {result_df['confidence'].mean():.4f}")
    
    return result_df


def interactive_predict():
    """
    Interactive prediction mode for single samples.
    """
    print("\n🍷 Wine Quality Predictor - Interactive Mode")
    print("="*50)
    
    # Load model
    model, scaler = load_local_model()
    
    while True:
        print("\nEnter wine features (or 'quit' to exit):")
        
        try:
            features = {}
            
            features['fixed acidity'] = float(input("  Fixed acidity (g/dm³): "))
            features['volatile acidity'] = float(input("  Volatile acidity (g/dm³): "))
            features['citric acid'] = float(input("  Citric acid (g/dm³): "))
            features['residual sugar'] = float(input("  Residual sugar (g/dm³): "))
            features['chlorides'] = float(input("  Chlorides (g/dm³): "))
            features['free sulfur dioxide'] = float(input("  Free SO2 (mg/dm³): "))
            features['total sulfur dioxide'] = float(input("  Total SO2 (mg/dm³): "))
            features['density'] = float(input("  Density (g/cm³): "))
            features['pH'] = float(input("  pH: "))
            features['sulphates'] = float(input("  Sulphates (g/dm³): "))
            features['alcohol'] = float(input("  Alcohol (%): "))
            
            result = predict_single(features, model, scaler)
            
            print(f"\n🍷 Predicted Quality: {result['quality']}")
            print(f"   Confidence: {result['confidence']:.2%}")
            print(f"   Probabilities: {result['probabilities']}")
            
        except ValueError:
            print("Invalid input. Please enter numeric values.")
        except KeyboardInterrupt:
            break
        
        cont = input("\nPredict another? (y/n): ")
        if cont.lower() != 'y':
            break
    
    print("\nGoodbye! 🍷")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Wine Quality Prediction")
    parser.add_argument("--mode", type=str, default="interactive",
                        choices=["interactive", "batch", "single"],
                        help="Prediction mode")
    parser.add_argument("--input", type=str, help="Input CSV file for batch mode")
    parser.add_argument("--output", type=str, default="predictions.csv",
                        help="Output file for batch predictions")
    parser.add_argument("--features", type=str,
                        help="JSON string of features for single prediction")
    parser.add_argument("--model-path", type=str, default="models/model.pkl",
                        help="Path to the model")
    parser.add_argument("--scaler-path", type=str, default="models/scaler.pkl",
                        help="Path to the scaler")
    
    args = parser.parse_args()
    
    if args.mode == "interactive":
        interactive_predict()
    
    elif args.mode == "batch":
        if not args.input:
            print("❌ Please provide --input for batch mode")
        else:
            predict_from_csv(
                args.input, args.output,
                args.model_path, args.scaler_path
            )
    
    elif args.mode == "single":
        if not args.features:
            print("❌ Please provide --features for single mode")
            print("   Example: --features '{\"fixed_acidity\": 7.4, ...}'")
        else:
            features = json.loads(args.features)
            model, scaler = load_local_model(args.model_path, args.scaler_path)
            result = predict_single(features, model, scaler)
            print(json.dumps(result, indent=2))
