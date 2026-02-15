"""
Unit tests for data preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys
import tempfile

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import (
    load_data, validate_data, get_feature_target_split,
    preprocess_data, get_data_hash
)


# Sample data fixture
@pytest.fixture
def sample_wine_data():
    """Create sample wine quality data for testing."""
    data = {
        'fixed acidity': [7.4, 7.8, 7.8, 11.2, 7.4],
        'volatile acidity': [0.7, 0.88, 0.76, 0.28, 0.7],
        'citric acid': [0.0, 0.0, 0.04, 0.56, 0.0],
        'residual sugar': [1.9, 2.6, 2.3, 1.9, 1.9],
        'chlorides': [0.076, 0.098, 0.092, 0.075, 0.076],
        'free sulfur dioxide': [11.0, 25.0, 15.0, 17.0, 11.0],
        'total sulfur dioxide': [34.0, 67.0, 54.0, 60.0, 34.0],
        'density': [0.9978, 0.9968, 0.997, 0.998, 0.9978],
        'pH': [3.51, 3.2, 3.26, 3.16, 3.51],
        'sulphates': [0.56, 0.68, 0.65, 0.58, 0.56],
        'alcohol': [9.4, 9.8, 9.8, 9.8, 9.4],
        'quality': [5, 5, 5, 6, 5]
    }
    return pd.DataFrame(data)


@pytest.fixture
def temp_csv_file(sample_wine_data):
    """Create a temporary CSV file with sample data."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        sample_wine_data.to_csv(f, sep=';', index=False)
        return f.name


class TestLoadData:
    """Tests for load_data function."""
    
    def test_load_data_returns_dataframe(self, temp_csv_file):
        """Test that load_data returns a DataFrame."""
        df = load_data(temp_csv_file)
        assert isinstance(df, pd.DataFrame)
    
    def test_load_data_correct_shape(self, temp_csv_file, sample_wine_data):
        """Test that loaded data has correct shape."""
        df = load_data(temp_csv_file)
        assert df.shape == sample_wine_data.shape
    
    def test_load_data_file_not_found(self):
        """Test that missing file raises error."""
        with pytest.raises(FileNotFoundError):
            load_data("nonexistent_file.csv")


class TestValidateData:
    """Tests for validate_data function."""
    
    def test_validate_data_passes(self, sample_wine_data):
        """Test validation passes for valid data."""
        assert validate_data(sample_wine_data) == True
    
    def test_validate_data_missing_columns(self, sample_wine_data):
        """Test validation fails for missing columns."""
        df = sample_wine_data.drop('quality', axis=1)
        with pytest.raises(ValueError, match="Missing columns"):
            validate_data(df)
    
    def test_validate_data_invalid_quality_range(self, sample_wine_data):
        """Test validation fails for invalid quality values."""
        df = sample_wine_data.copy()
        df.loc[0, 'quality'] = 15  # Invalid value
        with pytest.raises(ValueError, match="Quality values"):
            validate_data(df)


class TestFeatureTargetSplit:
    """Tests for get_feature_target_split function."""
    
    def test_split_returns_correct_types(self, sample_wine_data):
        """Test split returns DataFrame and Series."""
        X, y = get_feature_target_split(sample_wine_data)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
    
    def test_split_removes_target(self, sample_wine_data):
        """Test that target column is removed from features."""
        X, y = get_feature_target_split(sample_wine_data)
        assert 'quality' not in X.columns
    
    def test_split_correct_shapes(self, sample_wine_data):
        """Test correct shapes after split."""
        X, y = get_feature_target_split(sample_wine_data)
        assert X.shape[0] == len(y)
        assert X.shape[1] == sample_wine_data.shape[1] - 1


class TestPreprocessData:
    """Tests for preprocess_data function."""
    
    def test_preprocess_returns_dict(self, temp_csv_file):
        """Test preprocess_data returns a dictionary."""
        result = preprocess_data(temp_csv_file, save_scaler=False)
        assert isinstance(result, dict)
    
    def test_preprocess_required_keys(self, temp_csv_file):
        """Test that result contains required keys."""
        result = preprocess_data(temp_csv_file, save_scaler=False)
        required_keys = ['X_train', 'X_test', 'y_train', 'y_test', 
                        'feature_names', 'scaler', 'data_hash']
        for key in required_keys:
            assert key in result, f"Missing key: {key}"
    
    def test_preprocess_scaled_values(self, temp_csv_file):
        """Test that features are scaled (mean ~0, std ~1 for train)."""
        result = preprocess_data(temp_csv_file, save_scaler=False)
        X_train = result['X_train']
        
        # Mean should be close to 0
        assert np.allclose(X_train.mean(axis=0), 0, atol=0.5)
    
    def test_preprocess_test_size(self, temp_csv_file):
        """Test train-test split ratio."""
        result = preprocess_data(temp_csv_file, test_size=0.4, save_scaler=False)
        total = len(result['y_train']) + len(result['y_test'])
        test_ratio = len(result['y_test']) / total
        assert 0.35 <= test_ratio <= 0.45


class TestDataHash:
    """Tests for get_data_hash function."""
    
    def test_hash_returns_string(self, temp_csv_file):
        """Test that hash returns a string."""
        hash_val = get_data_hash(temp_csv_file)
        assert isinstance(hash_val, str)
    
    def test_hash_length(self, temp_csv_file):
        """Test that hash has expected length."""
        hash_val = get_data_hash(temp_csv_file)
        assert len(hash_val) == 8
    
    def test_hash_consistency(self, temp_csv_file):
        """Test that same file produces same hash."""
        hash1 = get_data_hash(temp_csv_file)
        hash2 = get_data_hash(temp_csv_file)
        assert hash1 == hash2


# Cleanup fixture
@pytest.fixture(autouse=True)
def cleanup(temp_csv_file):
    """Cleanup temporary files after tests."""
    yield
    if os.path.exists(temp_csv_file):
        os.unlink(temp_csv_file)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
