# The endpoints
from typing import Annotated
from fastapi import APIRouter, Depends, Request
from api.registry import ModelRegistry
from api.schemas import(
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfo,
    Prediction,
    PredictRequest,
    PredictResponse,
)

router = APIRouter()

def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry

RegistryDep = Annotated[ModelRegistry, Depends(get_registry)]

@router.get("/health", response_model=HealthResponse)
def health(registry: RegistryDep) -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=registry.names())

@router.get("/models", response_model=list[ModelInfo])
def list_models(registry: RegistryDep) -> list[ModelInfo]:
    return registry.infos()

@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, registry: RegistryDep) -> PredictResponse:
    model = registry.get(body.model)
    label, confidence = model.predict(body.text)
    return PredictResponse(label=label, confidence=confidence, model=body.model)

@router.post("/predict/batch",response_model=BatchPredictResponse)
def predict_batch(body: BatchPredictRequest, registry: RegistryDep) -> BatchPredictResponse:
    model = registry.get(body.model)
    results = [
        Prediction(label=label, confidence=confidence)
        for label, confidence  in model.predict_batch(body.texts)
    ]
    return BatchPredictResponse(model=body.model, results=results)