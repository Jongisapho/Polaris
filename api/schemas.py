from typing import Annotated, Literal
from pydantic import BaseModel, Field, StringConstraints


Label = Literal["negative", "neutral", "positive"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]

class PredictRequest(BaseModel):
    text: Text
    model: str = "bilstm"

class Prediction(BaseModel):
    label: Label
    confidence:float

class PredictResponse(Prediction):
    model: str

class BatchPredictRequest(BaseModel):
    texts: Annotated[list[Text], Field(min_length=1, max_length=100)]
    model: str = "bilstm"

class BatchPredictResponse(BaseModel):
    model: str
    results: list[Prediction]

class ModelInfo(BaseModel):
    name: str
    description: str
    confidence_range: tuple[float, float]

class HealthResponse(BaseModel):
    status: str
    models_loaded: list[str]
