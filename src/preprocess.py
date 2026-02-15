"""
Data Preprocessing Module for Wine Quality Prediction

This module handles:
- Loading the wine quality dataset
- Data validation and cleaning
- Feature engineering
- Train-test splitting
- Feature scaling
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import hashlib
import os
import joblib
from typing import Tuple, Dict, Any


def get_data_hash(filepath: str) -> str:
    """
    Generate MD5 hash of dataset for version tracking.
    
    Args:
        filepath: Path to the dataset file
        
    Returns:
        First 8 characters of MD5 hash
    """
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load wine quality dataset from CSV.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        DataFrame with wine quality data
    """
    # Wine quality dataset uses semicolon as separator
    df = pd.read_csv(filepath, sep=';')
    print(f"✅ Loaded dataset with shape: {df.shape}")
    return df


def validate_data(df: pd.DataFrame) -> bool:
    """
    Validate the dataset for expected columns and data quality.
    
    Args:
        df: Input DataFrame
        
    Returns:
        True if validation passes
        
    Raises:
        ValueError: If validation fails
    """
    expected_columns = [
        'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
        'chlorides', 'free sulfur dioxide', 'total sulfur dioxide', 'density',
        'pH', 'sulphates', 'alcohol', 'quality'
    ]
    
    # Check columns
    missing_cols = set(expected_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Check for nulls
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(f"⚠️ Warning: Found null values:\n{null_counts[null_counts > 0]}")
    
    # Check target variable range
    if not df['quality'].between(0, 10).all():
        raise ValueError("Quality values should be between 0 and 10")
    
    print("✅ Data validation passed")
    return True


def get_feature_target_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features and target.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (features DataFrame, target Series)
    """
    X = df.drop('quality', axis=1)
    y = df['quality']
    return X, y


def preprocess_data(
    filepath: str,
    test_size: float = 0.2,
    random_state: int = 42,
    save_scaler: bool = True,
    scaler_path: str = "models/scaler.pkl"
) -> Dict[str, Any]:
    """
    Complete preprocessing pipeline.
    
    Args:
        filepath: Path to the dataset
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
        save_scaler: Whether to save the fitted scaler
        scaler_path: Path to save the scaler
        
    Returns:
        Dictionary containing preprocessed data and metadata
    """
    # Load and validate
    df = load_data(filepath)
    validate_data(df)
    
    # Get data hash for versioning
    data_hash = get_data_hash(filepath)
    print(f"📊 Data hash: {data_hash}")
    
    # Split features and target
    X, y = get_feature_target_split(df)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"📊 Train set size: {len(X_train)}, Test set size: {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler if requested
    if save_scaler:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        print(f"✅ Scaler saved to {scaler_path}")
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train.values,
        'y_test': y_test.values,
        'feature_names': X.columns.tolist(),
        'scaler': scaler,
        'data_hash': data_hash,
        'X_train_df': X_train,  # Keep original for reference
        'X_test_df': X_test
    }


def get_data_summary(filepath: str) -> Dict[str, Any]:
    """
    Get summary statistics of the dataset.
    
    Args:
        filepath: Path to the dataset
        
    Returns:
        Dictionary with summary statistics
    """
    df = load_data(filepath)
    
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'target_distribution': df['quality'].value_counts().to_dict(),
        'feature_stats': df.describe().to_dict()
    }
    
    return summary


if __name__ == "__main__":
    # Test preprocessing
    data = preprocess_data("data/winequality-red.csv")
    print(f"\n✅ Preprocessing complete!")
    print(f"   - Training samples: {len(data['X_train'])}")
    print(f"   - Test samples: {len(data['X_test'])}")
    print(f"   - Features: {len(data['feature_names'])}")
    print(f"   - Data hash: {data['data_hash']}")
