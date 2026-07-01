"""Per-tag n-gram feature extraction."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from neural_tag_classifier.ops.dataset_validation import DatasetValidationError, validate_question_tag_csv
from neural_tag_classifier.text_processing import clean_text, normalized_text

NGRAM_TYPES = ("unigrams", "bigrams", "trigrams", "fourgrams", "fivegrams")
NGRAM_N_BY_TYPE = {"unigrams": 1, "bigrams": 2, "trigrams": 3, "fourgrams": 4, "fivegrams": 5}


class TagNgramExtractor:
    """Extract top word n-grams per tag from a question/tag CSV."""

    def __init__(self, train_csv_path: Path, top_k: int = 40):
        self.train_csv_path = Path(train_csv_path)
        self.top_k = top_k
        self.train_df = None
        self.tags_sorted = []

    def load_training_data(self) -> None:
        try:
            validation, self.train_df = validate_question_tag_csv(self.train_csv_path, return_df=True)
        except DatasetValidationError as exc:
            raise RuntimeError(f"Training CSV failed validation: {exc}") from exc

        self.train_df = self.train_df.dropna(subset=["question", "tag"]).copy()
        self.train_df["tag"] = self.train_df["tag"].astype(str).str.strip()
        self.train_df["question"] = self.train_df["question"].astype(str).map(
            lambda value: normalized_text(clean_text(value))
        )
        self.train_df = self.train_df[(self.train_df["tag"] != "") & (self.train_df["question"] != "")]
        self.tags_sorted = sorted(self.train_df["tag"].unique())

        print(f"Loaded {len(self.train_df)} samples from {self.train_csv_path}")
        print(f"Tags: {len(self.tags_sorted)}")

    @staticmethod
    def extract_ngrams(text: str, n: int) -> List[str]:
        words = str(text).split()
        return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]

    def extract_tag_ngrams(self, tag: str, n: int) -> Counter:
        questions = self.train_df[self.train_df["tag"] == tag]["question"]
        counts: Counter = Counter()
        for question in questions:
            counts.update(self.extract_ngrams(question, n))
        return counts

    def generate_ngram_features(self) -> Dict:
        if self.train_df is None:
            self.load_training_data()

        features = {
            "metadata": {
                "generated_date": datetime.now().isoformat(),
                "training_samples": len(self.train_df),
                "num_tags": len(self.tags_sorted),
                "top_k": self.top_k,
                "ngram_types": list(NGRAM_TYPES),
                "pattern_dim": len(self.tags_sorted) * len(NGRAM_TYPES),
            },
            "tags": {},
        }

        for tag in self.tags_sorted:
            tag_features = {}
            for ngram_type, n in NGRAM_N_BY_TYPE.items():
                counts = self.extract_tag_ngrams(tag, n)
                tag_features[ngram_type] = [
                    {"ngram": ngram, "frequency": freq, "rank": rank + 1}
                    for rank, (ngram, freq) in enumerate(counts.most_common(self.top_k))
                ]
            features["tags"][tag] = tag_features

        return features

    def generate_and_save(self, auto_path: Path, manual_path: Path | None = None, overwrite_manual: bool = True) -> Dict:
        features = self.generate_ngram_features()
        auto_path = Path(auto_path)
        auto_path.parent.mkdir(parents=True, exist_ok=True)
        with auto_path.open("w", encoding="utf-8") as handle:
            json.dump(features, handle, indent=2, ensure_ascii=False)

        if manual_path is not None and (overwrite_manual or not Path(manual_path).exists()):
            manual_path = Path(manual_path)
            manual_path.parent.mkdir(parents=True, exist_ok=True)
            with manual_path.open("w", encoding="utf-8") as handle:
                json.dump(features, handle, indent=2, ensure_ascii=False)

        return features


STSNgramExtractor = TagNgramExtractor
