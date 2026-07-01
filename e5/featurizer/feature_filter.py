"""Pattern-feature computation shared by trainer and inference.

Fully data-driven recipe (no hand-curated stoplists, no manual thresholds):
  - Use ALL n-grams from `auto_ngrams.json`.
  - Compute IDF per n-gram across the per-tag corpus: idf(g) = log(N / (1 + df(g))).
  - Per-tag feature = sum(idf of matched n-grams) / sum(idf of all tag n-grams).
  - Common-across-many-tags n-grams naturally get low weight; rare distinctive
    n-grams dominate. No hand-written stoplist is required.
  - 5 features per tag (one per n-gram type: uni/bi/tri/four/five).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

import numpy as np


NGRAM_TYPES = ("unigrams", "bigrams", "trigrams", "fourgrams", "fivegrams")
_NGRAM_N_BY_TYPE = {"unigrams": 1, "bigrams": 2, "trigrams": 3, "fourgrams": 4, "fivegrams": 5}


def extract_ngrams_from_dataframe(df, top_k: int = 20) -> dict:
    """Build a leakage-free `auto_ngrams.json`-shaped dict from a DataFrame slice.

    For each tag in `df` and each n-gram type, count word n-grams across that
    tag's rows and keep the top-K. Used by the trainer to derive n-grams from
    TRAIN ROWS ONLY (called after the split), eliminating the val-row leak in
    n-gram selection.
    """
    out_tags: Dict[str, Dict[str, list]] = {}
    for tag, group in df.groupby("tag"):
        per_type: Dict[str, Counter] = {ngt: Counter() for ngt in NGRAM_TYPES}
        for q in group["question"]:
            words = str(q).split()
            for ngt, n in _NGRAM_N_BY_TYPE.items():
                if len(words) < n:
                    continue
                for i in range(len(words) - n + 1):
                    per_type[ngt][" ".join(words[i:i + n])] += 1
        td: Dict[str, list] = {}
        for ngt in NGRAM_TYPES:
            top = per_type[ngt].most_common(top_k)
            td[ngt] = [
                {"ngram": ng, "frequency": cnt, "rank": rank + 1}
                for rank, (ng, cnt) in enumerate(top)
            ]
        out_tags[tag] = td
    return {"tags": out_tags}


def _build_tag_sets(features_json: dict) -> Dict[str, Dict[str, Set[str]]]:
    """Convert raw auto_ngrams.json into per-tag sets, no filtering."""
    out: Dict[str, Dict[str, Set[str]]] = {}
    for tag, td in features_json["tags"].items():
        out[tag] = {
            ngt: {
                item["ngram"]
                for item in td.get(ngt, [])
                if isinstance(item, dict) and "ngram" in item
            }
            for ngt in NGRAM_TYPES
        }
    return out


def _compute_idf(tag_sets: Dict[str, Dict[str, Set[str]]]) -> Dict[str, Dict[str, float]]:
    """idf(g) = log(N / (1 + df(g))) per n-gram type, where df is tag-coverage."""
    n_tags = len(tag_sets)
    out: Dict[str, Dict[str, float]] = {ngt: {} for ngt in NGRAM_TYPES}
    for ngt in NGRAM_TYPES:
        df: Counter = Counter()
        for tag_data in tag_sets.values():
            for ng in tag_data[ngt]:
                df[ng] += 1
        for ng, c in df.items():
            out[ngt][ng] = math.log(n_tags / (1 + c))
    return out


def _precompute_tag_norms(
    tag_sets: Dict[str, Dict[str, Set[str]]],
    idf: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """For each tag and ngram type, sum of IDFs over the tag's ngram set (denominator)."""
    out: Dict[str, Dict[str, float]] = {}
    for tag, sets_by_type in tag_sets.items():
        out[tag] = {ngt: sum(idf[ngt].get(ng, 0.0) for ng in sets_by_type[ngt]) for ngt in NGRAM_TYPES}
    return out


def build_filtered_tag_patterns(features_json: dict):
    """Return (tag_patterns, stats) — tag_patterns is opaque, consumed by compute_pattern_vector.

    Internally bundles: per-tag n-gram sets, global IDF tables, per-tag denominator norms.
    """
    tag_sets = _build_tag_sets(features_json)
    idf = _compute_idf(tag_sets)
    norms = _precompute_tag_norms(tag_sets, idf)
    bundle = {"_idf": idf, "_norms": norms, "tags": tag_sets}
    stats = {
        ngt + "_total": sum(len(td[ngt]) for td in tag_sets.values()) for ngt in NGRAM_TYPES
    }
    return bundle, stats


def extract_ngram_words(text: str, n: int) -> Set[str]:
    words = text.split()
    if len(words) < n:
        return set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def compute_pattern_vector(
    question: str,
    tag_patterns,
    tags_sorted: List[str],
) -> np.ndarray:
    """IDF-weighted signature coverage, 5 features per tag (one per n-gram type)."""
    idf = tag_patterns["_idf"]
    norms = tag_patterns["_norms"]
    tag_sets = tag_patterns["tags"]

    q = {ngt: extract_ngram_words(question, i + 1) for i, ngt in enumerate(NGRAM_TYPES)}

    feat: List[float] = []
    for tag in tags_sorted:
        sets_by_type = tag_sets[tag]
        norms_by_type = norms[tag]
        for ngt in NGRAM_TYPES:
            denom = norms_by_type[ngt]
            if denom <= 0:
                feat.append(0.0)
                continue
            matched = q[ngt] & sets_by_type[ngt]
            num = sum(idf[ngt].get(ng, 0.0) for ng in matched)
            feat.append(num / denom)
    return np.asarray(feat, dtype=np.float32)


def compute_pattern_matrix(
    questions: List[str],
    tag_patterns,
    tags_sorted: List[str],
) -> np.ndarray:
    return np.stack(
        [compute_pattern_vector(q, tag_patterns, tags_sorted) for q in questions],
        axis=0,
    )


def fit_normalizer(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """No-op for these bounded IDF-weighted features ([0,1]). LayerNorm handles scale."""
    n_cols = features.shape[1] if features.ndim == 2 else 0
    mean = np.zeros((1, n_cols), dtype=np.float32)
    std = np.ones((1, n_cols), dtype=np.float32)
    return mean, std


def transform(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((features - mean) / std).astype(np.float32)
