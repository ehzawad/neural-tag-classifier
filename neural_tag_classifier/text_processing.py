"""Generic text preprocessing for question/tag classification."""

from __future__ import annotations

import re
import logging
from typing import List

import pandas as pd

from neural_tag_classifier.ops.dataset_validation import normalize_question_tag_dataframe

logger = logging.getLogger(__name__)
_PUNCTUATION_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(sentence: str) -> str:
    """Lowercase text, remove punctuation, and collapse whitespace."""
    sentence = _PUNCTUATION_PATTERN.sub(" ", str(sentence).lower())
    return _WHITESPACE_PATTERN.sub(" ", sentence).strip()


def normalized_text(sentence: str) -> str:
    """Collapse whitespace after task-specific cleaning."""
    return _WHITESPACE_PATTERN.sub(" ", str(sentence)).strip()


def clean_csv(
    input_csv: str,
    columns_to_clean: List[str] | None = None,
    write_back: bool = False,
) -> pd.DataFrame:
    if columns_to_clean is None:
        columns_to_clean = ["question", "tag"]

    df = pd.read_csv(input_csv, encoding="utf-8", on_bad_lines="error")
    original_count = len(df)
    df.dropna(how="all", inplace=True)

    critical_columns = [col for col in columns_to_clean if col in df.columns]
    if critical_columns:
        before_nan = len(df)
        df = df.dropna(subset=critical_columns)
        removed = before_nan - len(df)
        if removed > 0:
            logger.warning(f"Removed {removed} rows with NaN in {critical_columns}")

    question_tag_cols = {"question", "tag"} & set(columns_to_clean) & set(df.columns)
    if question_tag_cols:
        df = normalize_question_tag_dataframe(df)

    for col in columns_to_clean:
        if col in df.columns:
            if col not in question_tag_cols:
                df[col] = df[col].astype(str).apply(lambda value: _WHITESPACE_PATTERN.sub(" ", value.strip()))
            df = df[df[col] != ""]

    cleaned_count = len(df)
    logger.info(f"Cleaned CSV: {original_count - cleaned_count} rows removed. Final row count: {cleaned_count}")

    if write_back:
        df.to_csv(input_csv, index=False, encoding="utf-8")

    return df
