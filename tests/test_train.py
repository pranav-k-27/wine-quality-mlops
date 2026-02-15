"""
Unit tests for model training module.
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys
import tempfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from train import (
    train_random_forest, train_logistic_regression,
    calculate_metrics
)


@pytest.fixture
def sample_training_data():
    """Create sample training data."""
    np.random.seed(42)
    n_samples = 100
    n_features = 11
    
    X_train = np.random.randn(n_samples, n_features)
    X_test = np.random.randn(n_samples // 5, n_features)
    
    # Create classification labels (quality 3-8)
    y_train = np.random.randint(3, 9, n_samples)
    y_test = np.random.randint(3, 9, n_samples // 5)
    
    return X_train, X_test, y_train, y_test


class TestTrainRandomForest:
    """Tests for train_random_forest function."""
    
    def test_returns_classifier(self, sample_training_data):
        """Test that function returns a RandomForestClassifier."""
        X_train, _, y_train, _ = sample_training_data
        model = train_random_forest(X_train, y_train)
        assert isinstance(model, RandomForestClassifier)
    
    def test_model_is_fitted(self, sample_training_data):
        """Test that model is fitted after training."""
        X_train, _, y_train, _ = sample_training_data
        model = train_random_forest(X_train, y_train)
        
        # Check if model has been fitted
        assert hasattr(model, 'classes_')
        assert hasattr(model, 'feature_importances_')
    
    def test_custom_parameters(self, sample_training_data):
        """Test that custom parameters are applied."""
        X_train, _, y_train, _ = sample_training_data
        model = train_random_forest(
            X_train, y_train,
            n_estimators=50,
            max_depth=5
        )
        
        assert model.n_estimators == 50
        assert model.max_depth == 5
    
    def test_can_predict(self, sample_training_data):
        """Test that model can make predictions."""
        X_train, X_test, y_train, _ = sample_training_data
        model = train_random_forest(X_train, y_train)
        
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
    
    def test_can_predict_proba(self, sample_training_data):
        """Test that model can predict probabilities."""
        X_train, X_test, y_train, _ = sample_training_data
        model = train_random_forest(X_train, y_train)
        
        probabilities = model.predict_proba(X_test)
        assert probabilities.shape[0] == len(X_test)
        
        # Probabilities should sum to 1
        assert np.allclose(probabilities.sum(axis=1), 1.0)


class TestTrainLogisticRegression:
    """Tests for train_logistic_regression function."""
    
    def test_returns_classifier(self, sample_training_data):
        """Test that function returns a LogisticRegression."""
        X_train, _, y_train, _ = sample_training_data
        model = train_logistic_regression(X_train, y_train)
        assert isinstance(model, LogisticRegression)
    
    def test_model_is_fitted(self, sample_training_data):
        """Test that model is fitted after training."""
        X_train, _, y_train, _ = sample_training_data
        model = train_logistic_regression(X_train, y_train)
        
        assert hasattr(model, 'classes_')
        assert hasattr(model, 'coef_')
    
    def test_custom_parameters(self, sample_training_data):
        """Test that custom parameters are applied."""
        X_train, _, y_train, _ = sample_training_data
        model = train_logistic_regression(
            X_train, y_train,
            C=0.5,
            max_iter=500
        )
        
        assert model.C == 0.5
        assert model.max_iter == 500


class TestCalculateMetrics:
    """Tests for calculate_metrics function."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions for metric testing."""
        y_true = np.array([3, 4, 5, 5, 6, 6, 7, 7, 8, 8])
        y_pred = np.array([3, 4, 5, 6, 6, 6, 7, 8, 8, 7])
        return y_true, y_pred
    
    def test_returns_dict(self, sample_predictions):
        """Test that function returns a dictionary."""
        y_true, y_pred = sample_predictions
        metrics = calculate_metrics(y_true, y_pred)
        assert isinstance(metrics, dict)
    
    def test_contains_required_metrics(self, sample_predictions):
        """Test that all required metrics are present."""
        y_true, y_pred = sample_predictions
        metrics = calculate_metrics(y_true, y_pred)
        
        required_metrics = [
            'accuracy', 'f1_score_weighted', 'f1_score_macro',
            'precision_weighted', 'recall_weighted'
        ]
        
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
    
    def test_metrics_in_valid_range(self, sample_predictions):
        """Test that metrics are in valid range [0, 1]."""
        y_true, y_pred = sample_predictions
        metrics = calculate_metrics(y_true, y_pred)
        
        for metric_name, value in metrics.items():
            assert 0 <= value <= 1, f"{metric_name} out of range: {value}"
    
    def test_perfect_predictions(self):
        """Test metrics for perfect predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])
        
        metrics = calculate_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['f1_score_weighted'] == 1.0
    
    def test_worst_predictions(self):
        """Test metrics for completely wrong predictions."""
        y_true = np.array([1, 1, 1, 1, 1])
        y_pred = np.array([2, 2, 2, 2, 2])
        
        metrics = calculate_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 0.0


class TestModelReproducibility:
    """Tests for model reproducibility."""
    
    def test_random_forest_reproducible(self, sample_training_data):
        """Test that Random Forest produces same results with same seed."""
        X_train, X_test, y_train, _ = sample_training_data
        
        model1 = train_random_forest(X_train, y_train, random_state=42)
        model2 = train_random_forest(X_train, y_train, random_state=42)
        
        pred1 = model1.predict(X_test)
        pred2 = model2.predict(X_test)
        
        assert np.array_equal(pred1, pred2)
    
    def test_logistic_regression_reproducible(self, sample_training_data):
        """Test that Logistic Regression produces same results with same seed."""
        X_train, X_test, y_train, _ = sample_training_data
        
        model1 = train_logistic_regression(X_train, y_train, random_state=42)
        model2 = train_logistic_regression(X_train, y_train, random_state=42)
        
        pred1 = model1.predict(X_test)
        pred2 = model2.predict(X_test)
        
        assert np.array_equal(pred1, pred2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
