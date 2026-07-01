# Neural Tag Classifier

Standalone text-to-tag classification with frozen sentence embeddings, per-tag
n-gram features, and a small PyTorch neural classifier head.

## What Remains

```text
neural_tag_classifier/
├── config.py                         # data/artifact paths and embedding config
├── data/prepare_trec.py              # public English sample dataset loader
├── featurizer/                       # per-tag n-gram features
├── inference/                        # neural classifier and predict CLI
├── ops/dataset_validation.py         # question/tag CSV validation
├── text_processing.py                # generic English text cleanup
├── training/train_tag_classifier.py  # train CLI
└── utils/model_cache.py              # shared SentenceTransformer cache
```

The expected training file is a CSV with exactly these columns:

```csv
question,tag
Who invented the telephone?,HUM
What is the capital of France?,LOC
```

## Public English Smoke Dataset

The included loader uses the public TREC question classification data referenced
by Hugging Face (`CogComp/trec`). TREC is small and question-shaped: 5.5k
training questions, 500 test questions, 6 coarse labels, and 50 fine labels.

Create a small coarse-label sample:

```bash
python3 -m neural_tag_classifier.data.prepare_trec --samples-per-tag 80
```

This writes:

```text
data/question_tag.csv
```

## Install

```bash
pip install -r requirements.txt
```

## Train

Fast smoke run:

```bash
python3 -m neural_tag_classifier.training.train_tag_classifier --epochs 3 --batch-size 32 --force
```

Default artifact output:

```text
artifacts/tag_classifier/
├── unified_tag_classifier.pth
├── unified_tag_classifier_metadata.json
└── unified_tag_classifier_ngrams.json
```

## Predict

```bash
python3 -m neural_tag_classifier.inference.tag_classifier_matcher \
  --question "Who invented the telephone?" \
  --top-k 3
```

The predictor returns only tags and confidences. There is no answer text layer.

## Use Your Own Data

Put your proprietary training rows in a private CSV with the same `question,tag`
schema and point the trainer at it:

```bash
python3 -m neural_tag_classifier.training.train_tag_classifier \
  --data /path/to/private_question_tag.csv \
  --models artifacts/tag_classifier \
  --epochs 20 \
  --force
```

Do not add private data to this repo if it should stay proprietary.
