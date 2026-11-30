import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.registry import ModelRegistry, load_default_registry
from api.routes import get_registry
from sentiment_core.labels import LABELS
from sentiment_core.models import BiLSTMSentimentModel, VaderSentimentModel
from tests.test_checkpoint import write_tiny_checkpoint


@pytest.fixture
def client(tmp_path):
    write_tiny_checkpoint(tmp_path)

    registry = ModelRegistry()
    registry.register("vader", VaderSentimentModel(), "test vader", (-1.0, 1.0))
    registry.register(
        "bilstm", BiLSTMSentimentModel.from_checkpoint(tmp_path), "test bilstm", (0.0, 1.0)
    )

    app.dependency_overrides[get_registry] = lambda: registry
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health_lists_loaded_models(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models_loaded": ["bilstm", "vader"]}


def test_models_endpoint_reports_confidence_ranges(client):
    response = client.get("/models")

    assert response.status_code == 200
    ranges = {m["name"]: m["confidence_range"] for m in response.json()}
    assert ranges == {"bilstm": [0.0, 1.0], "vader": [-1.0, 1.0]}

@pytest.mark.parametrize("model_name", ["vader", "bilstm"])
def test_predict_returns_valid_prediction(client, model_name):
    response = client.post("/predict", json={"text": "This is great", "model": model_name})

    assert response.status_code == 200
    body = response.json()
    assert body["label"] in LABELS
    assert isinstance(body["confidence"], float)
    assert body["model"] == model_name


def test_predict_defaults_to_bilstm(client):
    response = client.post("/predict", json={"text": "This is great"})

    assert response.status_code == 200
    assert response.json()["model"] == "bilstm"


@pytest.mark.parametrize("text", ["", "   "])
def test_predict_rejects_blank_text(client, text):
    response = client.post("/predict", json={"text": text})

    assert response.status_code == 422


def test_predict_rejects_missing_text(client):
    response = client.post("/predict", json={"model": "vader"})

    assert response.status_code == 422


def test_predict_rejects_unknown_model(client):
    response = client.post("/predict", json={"text": "hello", "model": "gpt"})

    assert response.status_code == 400
    assert response.json()["available_models"] == ["bilstm", "vader"]

def test_batch_preserves_input_order(client):
    texts = ["I love this", "I hate this"]
    response = client.post("/predict/batch", json={"texts": texts, "model": "vader"})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert [r["label"] for r in results] == ["positive", "negative"]


@pytest.mark.parametrize("texts", [[], ["ok"] * 101], ids=["empty", "too_many"])
def test_batch_rejects_bad_sizes(client, texts):
    response = client.post("/predict/batch", json={"texts": texts})

    assert response.status_code == 422


def test_registry_falls_back_to_vader_when_checkpoint_missing(tmp_path):
    registry = load_default_registry(tmp_path / "does_not_exist")

    assert registry.names() == ["vader"]


def test_startup_loads_registry_from_env(tmp_path, monkeypatch):
    write_tiny_checkpoint(tmp_path)
    monkeypatch.setenv("BILSTM_CHECKPOINT_DIR", str(tmp_path))

    with TestClient(app) as test_client:
        response = test_client.get("/health")

    assert response.json()["models_loaded"] == ["bilstm", "vader"]