"""
Model Serving API with FastAPI

This module provides:
- REST API for wine quality predictions
- Health check endpoint
- Prometheus metrics for monitoring
- Request/response logging
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import joblib
import os
import time
import logging
from typing import List, Optional
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Wine Quality Prediction API",
    description="API for predicting wine quality based on physicochemical properties",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
PREDICTIONS_TOTAL = Counter(
    'wine_predictions_total',
    'Total number of predictions made',
    ['quality_class']
)

PREDICTION_LATENCY = Histogram(
    'wine_prediction_latency_seconds',
    'Prediction latency in seconds',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

PREDICTION_ERRORS = Counter(
    'wine_prediction_errors_total',
    'Total number of prediction errors',
    ['error_type']
)

MODEL_INFO = Gauge(
    'wine_model_info',
    'Model information',
    ['model_type', 'version']
)

REQUESTS_IN_PROGRESS = Gauge(
    'wine_requests_in_progress',
    'Number of requests currently in progress'
)

# Model paths
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "models/scaler.pkl")

# Global model and scaler
model = None
scaler = None
model_loaded_at = None


class WineFeatures(BaseModel):
    """Input schema for wine features."""
    fixed_acidity: float = Field(..., ge=0, le=20, description="Fixed acidity (g/dm³)")
    volatile_acidity: float = Field(..., ge=0, le=2, description="Volatile acidity (g/dm³)")
    citric_acid: float = Field(..., ge=0, le=2, description="Citric acid (g/dm³)")
    residual_sugar: float = Field(..., ge=0, le=70, description="Residual sugar (g/dm³)")
    chlorides: float = Field(..., ge=0, le=1, description="Chlorides (g/dm³)")
    free_sulfur_dioxide: float = Field(..., ge=0, le=300, description="Free sulfur dioxide (mg/dm³)")
    total_sulfur_dioxide: float = Field(..., ge=0, le=500, description="Total sulfur dioxide (mg/dm³)")
    density: float = Field(..., ge=0.9, le=1.1, description="Density (g/cm³)")
    pH: float = Field(..., ge=2, le=5, description="pH value")
    sulphates: float = Field(..., ge=0, le=3, description="Sulphates (g/dm³)")
    alcohol: float = Field(..., ge=5, le=20, description="Alcohol (% by volume)")
    
    class Config:
        json_schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Response schema for predictions."""
    quality: int = Field(..., description="Predicted wine quality (3-8)")
    confidence: float = Field(..., description="Prediction confidence (0-1)")
    probabilities: dict = Field(..., description="Class probabilities")
    prediction_time_ms: float = Field(..., description="Prediction time in milliseconds")


class BatchWineFeatures(BaseModel):
    """Input schema for batch predictions."""
    samples: List[WineFeatures] = Field(..., description="List of wine samples")


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[PredictionResponse]
    total_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_loaded_at: Optional[str]
    uptime_seconds: float


# Startup event
@app.on_event("startup")
async def load_model():
    """Load model and scaler on startup."""
    global model, scaler, model_loaded_at
    
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            logger.info(f"✅ Model loaded from {MODEL_PATH}")
        else:
            logger.warning(f"⚠️ Model not found at {MODEL_PATH}")
        
        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
            logger.info(f"✅ Scaler loaded from {SCALER_PATH}")
        else:
            logger.warning(f"⚠️ Scaler not found at {SCALER_PATH}")
        
        model_loaded_at = datetime.now()
        
        # Set model info metric
        MODEL_INFO.labels(
            model_type=type(model).__name__ if model else "None",
            version="1.0.0"
        ).set(1)
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        PREDICTION_ERRORS.labels(error_type="model_load").inc()


def features_to_array(features: WineFeatures) -> np.ndarray:
    """Convert WineFeatures to numpy array."""
    return np.array([[
        features.fixed_acidity,
        features.volatile_acidity,
        features.citric_acid,
        features.residual_sugar,
        features.chlorides,
        features.free_sulfur_dioxide,
        features.total_sulfur_dioxide,
        features.density,
        features.pH,
        features.sulphates,
        features.alcohol
    ]])


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Wine Quality Prediction API",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    uptime = (datetime.now() - model_loaded_at).total_seconds() if model_loaded_at else 0
    
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        model_loaded_at=model_loaded_at.isoformat() if model_loaded_at else None,
        uptime_seconds=uptime
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(features: WineFeatures):
    """
    Predict wine quality for a single sample.
    
    Returns quality score (3-8) with confidence and class probabilities.
    """
    REQUESTS_IN_PROGRESS.inc()
    start_time = time.time()
    
    try:
        if model is None:
            PREDICTION_ERRORS.labels(error_type="model_not_loaded").inc()
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        if scaler is None:
            PREDICTION_ERRORS.labels(error_type="scaler_not_loaded").inc()
            raise HTTPException(status_code=503, detail="Scaler not loaded")
        
        # Prepare features
        feature_array = features_to_array(features)
        
        # Scale features
        scaled_features = scaler.transform(feature_array)
        
        # Predict
        prediction = model.predict(scaled_features)[0]
        probabilities = model.predict_proba(scaled_features)[0]
        confidence = float(max(probabilities))
        
        # Calculate latency
        latency = time.time() - start_time
        PREDICTION_LATENCY.observe(latency)
        
        # Increment prediction counter
        PREDICTIONS_TOTAL.labels(quality_class=str(prediction)).inc()
        
        # Get class labels and probabilities
        classes = model.classes_
        prob_dict = {str(int(c)): float(p) for c, p in zip(classes, probabilities)}
        
        logger.info(f"Prediction: quality={prediction}, confidence={confidence:.4f}, latency={latency*1000:.2f}ms")
        
        return PredictionResponse(
            quality=int(prediction),
            confidence=confidence,
            probabilities=prob_dict,
            prediction_time_ms=latency * 1000
        )
        
    except HTTPException:
        raise
    except Exception as e:
        PREDICTION_ERRORS.labels(error_type="prediction_error").inc()
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        REQUESTS_IN_PROGRESS.dec()


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(batch: BatchWineFeatures):
    """
    Predict wine quality for multiple samples.
    
    Accepts a list of samples and returns predictions for each.
    """
    start_time = time.time()
    predictions = []
    
    for sample in batch.samples:
        pred = await predict(sample)
        predictions.append(pred)
    
    total_time = (time.time() - start_time) * 1000
    
    return BatchPredictionResponse(
        predictions=predictions,
        total_time_ms=total_time
    )


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_type": type(model).__name__,
        "classes": model.classes_.tolist() if hasattr(model, 'classes_') else None,
        "n_features": model.n_features_in_ if hasattr(model, 'n_features_in_') else None,
        "feature_names": [
            "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
            "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
            "pH", "sulphates", "alcohol"
        ]
    }
    
    # Add Random Forest specific info
    if hasattr(model, 'n_estimators'):
        info["n_estimators"] = model.n_estimators
        info["max_depth"] = model.max_depth
        info["feature_importances"] = dict(zip(
            info["feature_names"],
            model.feature_importances_.tolist()
        ))
    
    return info


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    
    uvicorn.run(
        "serve:app",
        host=host,
        port=port,
        reload=True,
        log_level="info"
    )
