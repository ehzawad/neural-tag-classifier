"""Project configuration for standalone tag classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_CSV = DATA_DIR / "question_tag.csv"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
FEATURES_DIR = ARTIFACT_DIR / "features"
CLASSIFIER_DIR = ARTIFACT_DIR / "tag_classifier"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingTextConfig:
    """Text prefixing hook for embedding backbones.

    Most SentenceTransformer models expect plain text. If you switch to an E5
    model, set USE_PREFIXES=True and adjust QUERY_PREFIX.
    """

    USE_PREFIXES: bool = False
    EMBEDDING_MODEL_ID: str = "all-minilm-l6-v2"
    QUERY_PREFIX: str = "query: "
    QUERY_PREFIX_ID: str = "plain_text_v1"

    @classmethod
    def format_query(cls, text: str) -> str:
        return cls.QUERY_PREFIX + text if cls.USE_PREFIXES else text

    @classmethod
    def format_queries_batch(cls, texts: List[str]) -> List[str]:
        if not cls.USE_PREFIXES:
            return texts
        return [cls.QUERY_PREFIX + text for text in texts]

    @classmethod
    def get_metadata(cls) -> Dict[str, object]:
        return {
            "use_prefixes": cls.USE_PREFIXES,
            "embedding_model_id": cls.EMBEDDING_MODEL_ID,
            "query_prefix": cls.QUERY_PREFIX if cls.USE_PREFIXES else None,
            "query_prefix_id": cls.QUERY_PREFIX_ID,
        }

    @classmethod
    def get_cache_key(cls) -> str:
        import json

        return json.dumps(cls.get_metadata(), sort_keys=True)


def resolve_project_path(path: Optional[str | Path], default: Path) -> Path:
    raw = default if path is None else Path(path)
    return raw if raw.is_absolute() else PROJECT_ROOT / raw


@dataclass
class TagClassifierConfig:
    """Config consumed by the inference matcher."""

    models_dir: Path = CLASSIFIER_DIR
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    top_k: int = 5
    ngram_mode: str = "auto"

    def __post_init__(self):
        self.models_dir = resolve_project_path(self.models_dir, CLASSIFIER_DIR)
