# Loads the models once and finds them by name

import logging
import os
from pathlib import Path

from api.schemas import ModelInfo
from sentiment_core.models import (
    BiLSTMSentimentModel,
    SentimentModel,
    VaderSentimentModel,
)

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_DIR = "checkpoints/baseline"


# custom error 
class UnknownModelError(Exception):
    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(f"Unknown model '{name}'. Available: {', '.join(available)}")
        self.name = name
        self.available = available

class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, SentimentModel] = {}
        self._info: dict[str, ModelInfo] = {}

    def register(
            self,
            name: str,
            model: SentimentModel,
            description: str,
            confidence_range: tuple[float, float],
    ) -> None:
        self._models[name] = model
        self._info[name] = ModelInfo(
            name=name,
            description=description,
            confidence_range=confidence_range
        )

    def get(self, name: str) -> SentimentModel:
        try:
            return self._models[name]
        except KeyError:
            raise UnknownModelError(name, self.names()) from None

    def names(self) -> list[str]:
        return sorted(self._models)

    def infos(self) -> list[ModelInfo]:
        return [self._info[name] for name in self.names()]

def load_default_registry(checkpoint_dir: str | Path | None = None) -> ModelRegistry:
    directory = Path(
        checkpoint_dir or os.getenv("BiLSTM_CHECKPOINT_DIR", DEFAULT_CHECKPOINT_DIR)
    )

    registry = ModelRegistry()

    registry.register(
        "vader",
        VaderSentimentModel(),
        "Rule-Based lexicon Model (VADER). Confidence is the compound score.",
        (-1.0, 1.0)
    )

    if directory.is_dir():
        registry.register(
            "bilstm",
            BiLSTMSentimentModel.from_checkpoint(directory),
            "Bidirectional LSTM trainedon TweetEval. Confidence is softmax probability.",
            (0.0, 1.0)
        )
    else:
        logger.warning(
            "BiLSTM checkpoint directory not found at %s. Serving VADER only.", directory
        )

    return registry