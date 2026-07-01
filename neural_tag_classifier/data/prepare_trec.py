"""Prepare a small public English question-classification dataset.

Source: the original TREC question classification files referenced by
Hugging Face `CogComp/trec`.

Output schema: question,tag
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from neural_tag_classifier.config import TRAIN_CSV, resolve_project_path

TREC_TRAIN_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label"


def parse_args():
    parser = argparse.ArgumentParser(description="Create data/question_tag.csv from the public TREC dataset")
    parser.add_argument("--output", default=str(TRAIN_CSV), help="Output CSV path")
    parser.add_argument("--samples-per-tag", type=int, default=80, help="Rows per label; 0 means all train rows")
    parser.add_argument(
        "--label-level",
        choices=("coarse", "fine"),
        default="coarse",
        help="Use TREC coarse labels (6 classes) or fine labels (50 classes)",
    )
    parser.add_argument("--source-url", default=TREC_TRAIN_URL, help="TREC train file URL")
    return parser.parse_args()


def _iter_trec_rows(source_url: str):
    with urlopen(source_url, timeout=60) as response:
        for raw_line in response:
            line = raw_line.replace(b"\xf0", b" ").decode("latin-1").strip()
            if not line:
                continue
            label, _, question = line.partition(" ")
            if ":" not in label or not question:
                continue
            coarse_label = label.split(":", 1)[0]
            fine_label = label
            yield question, coarse_label, fine_label


def main():
    args = parse_args()
    output_path = resolve_project_path(args.output, TRAIN_CSV)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    counts: Counter[str] = Counter()
    for question, coarse_label, fine_label in _iter_trec_rows(args.source_url):
        tag = coarse_label if args.label_level == "coarse" else fine_label
        if args.samples_per_tag and counts[tag] >= args.samples_per_tag:
            continue
        rows.append({"question": question, "tag": tag})
        counts[tag] += 1

    if not rows:
        raise RuntimeError("No rows were parsed from the TREC source file.")

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Wrote {len(df)} rows to {output_path}")
    print(f"Tags: {df['tag'].nunique()}")
    for tag, count in sorted(counts.items()):
        print(f"  {tag}: {count}")


if __name__ == "__main__":
    main()
