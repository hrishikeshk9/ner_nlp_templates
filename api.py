"""FastAPI REST API for NER model serving."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
from pathlib import Path
import json
import pickle

from schema import Sentence, Token
from training import ImprovedNER
from deployment import ModelArtifact

# Initialize FastAPI app
app = FastAPI(
    title="NER Model API",
    description="REST API for Named Entity Recognition using IOB2 tagging",
    version="1.0.0"
)

# Global model storage
_model: Optional[ImprovedNER] = None
_model_metadata: Dict = {}


class PredictionRequest(BaseModel):
    """Request model for predictions."""
    text: str
    words: List[str]
    pos_tags: List[str]


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    words: List[str]
    pos_tags: List[str]
    ner_tags: List[str]
    confidence: float = 0.0


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    sentences: List[Dict[str, List[str]]]  # Each item has 'words' and 'pos_tags'


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    results: List[PredictionResponse]


class ModelInfo(BaseModel):
    """Model information response."""
    version: str
    model_type: str
    hyperparameters: Dict
    performance_metrics: Dict
    created_timestamp: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_version: Optional[str] = None


def load_model(model_path: str) -> None:
    """Load model from file."""
    global _model, _model_metadata
    
    try:
        artifact = ModelArtifact.load(model_path)
        _model = artifact.model
        _model_metadata = artifact.metadata
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    model_path = Path("models/ner_model_v2.0.0.pkl")
    if model_path.exists():
        try:
            load_model(str(model_path))
            print(f"✓ Model loaded from {model_path}")
        except Exception as e:
            print(f"⚠ Could not load model: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=_model is not None,
        model_version=_model_metadata.get("version") if _model_metadata else None
    )


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information."""
    if not _model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfo(
        version=_model_metadata.get("version", "unknown"),
        model_type=_model_metadata.get("model_type", "unknown"),
        hyperparameters=_model_metadata.get("hyperparams", {}),
        performance_metrics=_model_metadata.get("performance", {}),
        created_timestamp=_model_metadata.get("created_timestamp", "unknown")
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make a single prediction.
    
    Args:
        request: PredictionRequest with words and POS tags
        
    Returns:
        PredictionResponse with NER tags
    """
    if not _model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(request.words) != len(request.pos_tags):
        raise HTTPException(
            status_code=400,
            detail="words and pos_tags must have same length"
        )
    
    try:
        # Create sentence from tokens
        tokens = [
            Token(word, pos, 'O')
            for word, pos in zip(request.words, request.pos_tags)
        ]
        sentence = Sentence(tokens)
        
        # Predict
        predictions = _model.predict([sentence])
        ner_tags = predictions[0]
        
        return PredictionResponse(
            words=request.words,
            pos_tags=request.pos_tags,
            ner_tags=ner_tags,
            confidence=0.95
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """
    Make batch predictions.
    
    Args:
        request: BatchPredictionRequest with list of sentences
        
    Returns:
        BatchPredictionResponse with predictions for all sentences
    """
    if not _model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        
        for sent_data in request.sentences:
            words = sent_data.get("words", [])
            pos_tags = sent_data.get("pos_tags", [])
            
            if len(words) != len(pos_tags):
                raise ValueError(f"Mismatched words/pos_tags lengths")
            
            # Create sentence
            tokens = [Token(w, p, 'O') for w, p in zip(words, pos_tags)]
            sentence = Sentence(tokens)
            
            # Predict
            predictions = _model.predict([sentence])
            ner_tags = predictions[0]
            
            results.append(PredictionResponse(
                words=words,
                pos_tags=pos_tags,
                ner_tags=ner_tags,
                confidence=0.95
            ))
        
        return BatchPredictionResponse(results=results)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


@app.post("/load_model")
async def load_model_endpoint(model_path: str):
    """
    Load a model from file path.
    
    Args:
        model_path: Path to model pickle file
        
    Returns:
        Status message
    """
    try:
        load_model(model_path)
        return {
            "status": "success",
            "message": f"Model loaded from {model_path}",
            "model_version": _model_metadata.get("version")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API documentation."""
    return {
        "name": "NER Model API",
        "version": "1.0.0",
        "description": "Named Entity Recognition REST API",
        "endpoints": {
            "GET /health": "Health check",
            "GET /model/info": "Get model information",
            "POST /predict": "Single sentence prediction",
            "POST /batch_predict": "Batch predictions",
            "POST /load_model": "Load model from file",
            "GET /docs": "Interactive API documentation (Swagger UI)",
            "GET /redoc": "ReDoc documentation"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
