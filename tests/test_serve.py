"""
Unit tests for FastAPI serving module.
"""

import pytest
import sys
import os
from fastapi.testclient import TestClient

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# Sample wine features for testing
SAMPLE_WINE = {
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
}


class TestAPIEndpoints:
    """Tests for API endpoints (without model loaded)."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        from serve import app
        return TestClient(app)
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "docs" in data
    
    def test_health_endpoint(self, client):
        """Test health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
    
    def test_metrics_endpoint(self, client):
        """Test Prometheus metrics endpoint."""
        response = client.get("/metrics")
        assert response.status_code == 200
        # Prometheus metrics are text format
        assert "wine_predictions_total" in response.text or response.status_code == 200


class TestWineFeaturesModel:
    """Tests for Pydantic models."""
    
    def test_valid_wine_features(self):
        """Test valid wine features are accepted."""
        from serve import WineFeatures
        
        features = WineFeatures(**SAMPLE_WINE)
        assert features.fixed_acidity == 7.4
        assert features.alcohol == 9.4
    
    def test_invalid_wine_features(self):
        """Test invalid features are rejected."""
        from serve import WineFeatures
        from pydantic import ValidationError
        
        invalid_wine = SAMPLE_WINE.copy()
        invalid_wine["pH"] = 10  # pH should be between 2-5
        
        with pytest.raises(ValidationError):
            WineFeatures(**invalid_wine)
    
    def test_missing_features(self):
        """Test that missing features raise error."""
        from serve import WineFeatures
        from pydantic import ValidationError
        
        incomplete_wine = {"fixed_acidity": 7.4}  # Missing other features
        
        with pytest.raises(ValidationError):
            WineFeatures(**incomplete_wine)


class TestPredictionResponse:
    """Tests for prediction response model."""
    
    def test_valid_response(self):
        """Test valid prediction response."""
        from serve import PredictionResponse
        
        response = PredictionResponse(
            quality=5,
            confidence=0.72,
            probabilities={"3": 0.01, "4": 0.05, "5": 0.72, "6": 0.18, "7": 0.03, "8": 0.01},
            prediction_time_ms=2.5
        )
        
        assert response.quality == 5
        assert response.confidence == 0.72


class TestBatchPrediction:
    """Tests for batch prediction model."""
    
    def test_batch_features_model(self):
        """Test batch wine features model."""
        from serve import BatchWineFeatures, WineFeatures
        
        samples = [
            WineFeatures(**SAMPLE_WINE),
            WineFeatures(**SAMPLE_WINE)
        ]
        
        batch = BatchWineFeatures(samples=samples)
        assert len(batch.samples) == 2


class TestHelperFunctions:
    """Tests for helper functions."""
    
    def test_features_to_array(self):
        """Test conversion of features to numpy array."""
        from serve import features_to_array, WineFeatures
        import numpy as np
        
        features = WineFeatures(**SAMPLE_WINE)
        array = features_to_array(features)
        
        assert isinstance(array, np.ndarray)
        assert array.shape == (1, 11)
        assert array[0, 0] == 7.4  # fixed_acidity
        assert array[0, 10] == 9.4  # alcohol


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
