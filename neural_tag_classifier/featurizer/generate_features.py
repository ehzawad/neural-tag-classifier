#!/usr/bin/env python
"""Generate per-tag n-gram features for the classifier."""

from __future__ import annotations

import argparse

from neural_tag_classifier.config import FEATURES_DIR, TRAIN_CSV, resolve_project_path
from neural_tag_classifier.featurizer.ngram_extractor import TagNgramExtractor


def parse_args():
    parser = argparse.ArgumentParser(description="Generate per-tag n-gram features")
    parser.add_argument("--input", default=str(TRAIN_CSV), help="CSV with question,tag columns")
    parser.add_argument("--output", default=str(FEATURES_DIR / "auto_ngrams.json"), help="Output JSON path")
    parser.add_argument("--top-k", type=int, default=40, help="Top n-grams per tag")
    return parser.parse_args()


def main():
    args = parse_args()
    input_csv = resolve_project_path(args.input, TRAIN_CSV)
    output_path = resolve_project_path(args.output, FEATURES_DIR / "auto_ngrams.json")

    extractor = TagNgramExtractor(train_csv_path=input_csv, top_k=args.top_k)
    features = extractor.generate_and_save(auto_path=output_path)

    print(f"Wrote n-gram features to {output_path}")
    print(f"Tags: {len(features['tags'])}")


if __name__ == "__main__":
    main()
