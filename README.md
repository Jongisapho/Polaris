# Polaris

Comparing a rule-based sentiment model (VADER) against a deep learning model (BiLSTM) as part of Honours research, built into a distributed pipeline: Python (FastAPI) for model inference, Java (Spring Boot) for ingestion and orchestration, PostgreSQL for result storage.

## Status
- Phase 1: Python ML core (VADER and BiLSTM behind a shared interface, training, checkpoint loading): complete
- Phase 2: FastAPI inference service with batched BiLSTM inference: complete
- Phase 3: Java Spring Boot gateway: next
- Later: queue, PostgreSQL persistence, final evaluation of both models on the test split

## Structure
- `sentiment_core/` - model code: labels, preprocessing, BiLSTM architecture, VADER and BiLSTM models, data loading, training
- `api/` - FastAPI service: schemas, model registry, endpoints, app setup
- `scripts/` - entry points (`train_bilstm.py`)
- `tests/` - unit and API tests
- `notebooks/` - exploration scripts and `data_notes.md`
- `results/` - recorded training history
- `data/` - placeholder; the dataset is downloaded automatically by the Hugging Face `datasets` library
- `checkpoints/` - trained weights, vocabulary and config (not committed)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

Checkpoints are not stored in this repository. To produce one:

```bash
python -m scripts.train_bilstm
```

This trains the BiLSTM on the TweetEval sentiment split and writes the weights, vocabulary and config to `checkpoints/`. The service loads the folder `checkpoints/baseline` by default, so copy a finished run there (or set the variable below).

## Running the service

From the project root:

```bash
uvicorn api.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

If no BiLSTM checkpoint is found, the service starts with VADER only and logs a warning. A checkpoint that exists but is corrupt stops startup.

## Endpoints

| Method | Path             | Purpose                                                |
|--------|------------------|--------------------------------------------------------|
| GET    | `/health`        | Service status and which models loaded                 |
| GET    | `/models`        | Model descriptions and confidence ranges               |
| POST   | `/predict`       | Score one text                                         |
| POST   | `/predict/batch` | Score 1 to 100 texts; `results[i]` matches `texts[i]`  |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I really love this!", "model": "vader"}'
```

The response has the form:

```json
{"label": "positive", "confidence": 0.0, "model": "vader"}
```

where `label` is `negative`, `neutral` or `positive`, and `confidence` is a number (see the next section for its scale). If `model` is omitted, it defaults to `bilstm`.

Errors:
- `422` for invalid input: blank text, text over 1000 characters, an empty batch, or more than 100 texts
- `400` for an unknown model name, with the valid names listed

## Confidence scales differ by model

VADER returns a compound score in [-1, 1]. The BiLSTM returns a softmax probability in [0, 1]. The two numbers are not comparable; `GET /models` reports each range.

## Configuration

| Variable                | Default                | Meaning                                  |
|-------------------------|------------------------|------------------------------------------|
| `BILSTM_CHECKPOINT_DIR` | `checkpoints/baseline` | Folder with weights, vocab and config    |

## Results so far

| Model | Split      | Macro-F1 |
|-------|------------|----------|
| BiLSTM (baseline, class-weighted, no dropout) | Validation | 0.6076 |

VADER has not been scored yet, and the test split has not been used. Details and caveats (class imbalance, train/test distribution shift, early overfitting) are in `notebooks/data_notes.md`.

## Tests

```bash
pytest tests/ -v
```

API and checkpoint tests build a tiny throwaway checkpoint, so no trained weights are needed to run the suite. The data tests download TweetEval on first run.