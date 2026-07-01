"""Inference wrapper for the standalone tag classifier."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from neural_tag_classifier.config import CLASSIFIER_DIR, DEFAULT_EMBEDDING_MODEL, EmbeddingTextConfig, TagClassifierConfig
from neural_tag_classifier.featurizer.feature_filter import build_filtered_tag_patterns, compute_pattern_vector
from neural_tag_classifier.inference.unified_tag_classifier import UnifiedTagClassifier
from neural_tag_classifier.text_processing import clean_text, normalized_text
from neural_tag_classifier.utils.model_cache import get_shared_embedding_model

logger = logging.getLogger(__name__)


class TagClassifierMatcher:
    """Predict tags and confidences with a trained UnifiedTagClassifier."""

    def __init__(self, config: TagClassifierConfig):
        self.config = config
        self.models_dir = Path(config.models_dir)
        self.embedding_model_name = config.embedding_model
        self.device: Optional[torch.device] = None
        self.embedding_model: Optional[SentenceTransformer] = None
        self.model: Optional[UnifiedTagClassifier] = None
        self.tag_encoder: list[str] = []
        self.pattern_mean = None
        self.pattern_std = None
        self.tag_patterns = None
        self.tags_sorted = []
        self.num_tags = 0
        self.val_acc = 0.0
        self.skip_patterns = False

    @staticmethod
    def _select_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def initialize(self) -> None:
        self.device = self._select_device()
        model_file = self.models_dir / "unified_tag_classifier.pth"
        if not model_file.exists():
            raise FileNotFoundError(f"Classifier model not found at {model_file}. Train it first.")

        checkpoint = torch.load(model_file, map_location=self.device, weights_only=False)
        self.embedding_model_name = checkpoint.get("embedding_model", self.embedding_model_name)
        self.num_tags = int(checkpoint["num_tags"])
        self.val_acc = float(checkpoint.get("best_val_acc", 0.0))
        self.tag_encoder = list(checkpoint["tag_encoder_classes"])
        self.skip_patterns = bool(checkpoint.get("skip_patterns", False))
        pattern_dim = int(checkpoint.get("pattern_dim", 0))

        logger.info("Loading embedding model: %s", self.embedding_model_name)
        self.embedding_model = get_shared_embedding_model(self.embedding_model_name)

        if self.skip_patterns or pattern_dim == 0:
            self.pattern_mean = None
            self.pattern_std = None
            self.tag_patterns = {}
            self.tags_sorted = []
            pattern_dim = 0
        else:
            self.pattern_mean = np.array(checkpoint["pattern_mean"], dtype=np.float32).squeeze()
            self.pattern_std = np.array(checkpoint["pattern_std"], dtype=np.float32).squeeze()
            self._load_ngram_patterns()
            ckpt_tags_sorted = checkpoint.get("tags_sorted_for_patterns") or []
            if ckpt_tags_sorted and self.tags_sorted != list(ckpt_tags_sorted):
                raise ValueError("Tag order mismatch between checkpoint and n-gram sidecar.")
            if pattern_dim != len(self.tags_sorted) * 5:
                raise ValueError(f"Pattern dim mismatch: checkpoint={pattern_dim}, sidecar={len(self.tags_sorted) * 5}")

        self.model = UnifiedTagClassifier(
            embedding_dim=self.embedding_model.get_sentence_embedding_dimension(),
            pattern_dim=pattern_dim,
            num_tags=self.num_tags,
            dropout=0.2,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        logger.info("Classifier ready: %d tags, val accuracy %.2f%%", self.num_tags, self.val_acc)

    def _load_ngram_patterns(self) -> None:
        sidecar = self.models_dir / "unified_tag_classifier_ngrams.json"
        if not sidecar.exists():
            raise FileNotFoundError(f"N-gram sidecar missing at {sidecar}. Retrain the classifier.")

        with sidecar.open("r", encoding="utf-8") as handle:
            features = json.load(handle)

        self.tag_patterns, _ = build_filtered_tag_patterns(features)
        self.tags_sorted = sorted(self.tag_patterns["tags"].keys())

    def _preprocess(self, question: str) -> str:
        return normalized_text(clean_text(question))

    def _compute_pattern_features(self, question: str) -> np.ndarray:
        return compute_pattern_vector(question, self.tag_patterns, self.tags_sorted)

    def predict(
        self,
        question: str,
        top_k: int = 3,
        precomputed_embedding: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if self.model is None or self.embedding_model is None:
            raise RuntimeError("TagClassifierMatcher.initialize() must be called before predict().")

        processed_question = self._preprocess(question)
        if precomputed_embedding is not None:
            embedding = precomputed_embedding
        else:
            embedding = self.embedding_model.encode(
                [EmbeddingTextConfig.format_query(processed_question)],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]

        emb_tensor = torch.FloatTensor(embedding).unsqueeze(0).to(self.device)

        if self.skip_patterns:
            pat_tensor = None
        else:
            pattern = self._compute_pattern_features(processed_question)
            pattern = (pattern - self.pattern_mean) / self.pattern_std
            pat_tensor = torch.FloatTensor(pattern).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(emb_tensor, pat_tensor)
            probs = F.softmax(logits, dim=1)[0]
            top_probs, top_indices = torch.topk(probs, min(top_k, len(probs)))
            top_probs = top_probs.cpu().numpy()
            top_indices = top_indices.cpu().numpy()

        predictions = [
            {"tag": self.tag_encoder[int(idx)], "confidence": float(prob)}
            for idx, prob in zip(top_indices, top_probs)
        ]
        return {
            "query": question,
            "normalized_query": processed_question,
            "results": predictions,
            "metadata": {"num_candidates": len(predictions)},
        }

    def search(self, query: str, top_k: int, precomputed_embedding: Optional[np.ndarray] = None) -> Dict[str, Any]:
        start = time.time()
        response = self.predict(query, top_k, precomputed_embedding=precomputed_embedding)
        response["metadata"]["inference_time_ms"] = round((time.time() - start) * 1000, 2)
        return response


def parse_args():
    parser = argparse.ArgumentParser(description="Predict tags with a trained classifier")
    parser.add_argument("--models", default=str(CLASSIFIER_DIR), help="Directory with classifier artifacts")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="Fallback embedding model")
    parser.add_argument("--question", required=True, help="Text to classify")
    parser.add_argument("--top-k", type=int, default=3, help="Number of tags to return")
    parser.add_argument("--json", action="store_true", help="Print raw JSON")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()
    matcher = TagClassifierMatcher(
        TagClassifierConfig(models_dir=Path(args.models), embedding_model=args.embedding_model, top_k=args.top_k)
    )
    matcher.initialize()
    result = matcher.search(args.question, top_k=args.top_k)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"Question: {result['query']}")
    for rank, item in enumerate(result["results"], start=1):
        print(f"{rank}. {item['tag']} ({item['confidence']:.4f})")
    print(f"Inference: {result['metadata']['inference_time_ms']} ms")


if __name__ == "__main__":
    main()
