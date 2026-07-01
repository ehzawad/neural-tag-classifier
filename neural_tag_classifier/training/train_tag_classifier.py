"""Train the standalone neural tag classifier.

Input CSV schema:
    question,tag

The model uses frozen SentenceTransformer embeddings plus optional per-tag
n-gram pattern features, then trains a small PyTorch classifier head.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural_tag_classifier.config import (
    CLASSIFIER_DIR,
    DEFAULT_EMBEDDING_MODEL,
    TRAIN_CSV,
    EmbeddingTextConfig,
    resolve_project_path,
)
from neural_tag_classifier.featurizer.feature_filter import (
    build_filtered_tag_patterns,
    compute_pattern_matrix,
    extract_ngrams_from_dataframe,
    fit_normalizer,
    transform as transform_patterns,
)
from neural_tag_classifier.inference import UnifiedTagClassifier
from neural_tag_classifier.ops.dataset_validation import (
    DatasetValidationError,
    normalize_question_tag_dataframe,
    validate_question_tag_csv,
)
from neural_tag_classifier.text_processing import clean_text, normalized_text
from neural_tag_classifier.utils.model_cache import get_shared_embedding_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def compute_fingerprint(cache_inputs: list[Path], cache_extra: str) -> str:
    hasher = hashlib.sha256()
    for path in cache_inputs:
        if path.exists():
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(65536), b""):
                    hasher.update(chunk)
    hasher.update(cache_extra.encode("utf-8"))
    return hasher.hexdigest()[:16]


class TagDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, patterns: np.ndarray, labels: np.ndarray):
        self.embeddings = embeddings
        self.patterns = patterns
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.FloatTensor(self.embeddings[idx]),
            torch.FloatTensor(self.patterns[idx]),
            torch.LongTensor([self.labels[idx]])[0],
        )


class TagClassifierTrainer:
    def __init__(
        self,
        train_csv: Path = TRAIN_CSV,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        skip_patterns: bool = False,
        ngram_top_k: int = 20,
    ):
        self.train_csv = Path(train_csv)
        self.embedding_model_name = embedding_model
        self.skip_patterns = skip_patterns
        self.ngram_top_k = ngram_top_k
        self.embedding_model = None
        self.device = "cpu"
        self.tag_encoder = LabelEncoder()

    def load_data(self) -> pd.DataFrame:
        logger.info("Loading training data from %s", self.train_csv)
        try:
            validation, df_train = validate_question_tag_csv(self.train_csv, return_df=True)
        except DatasetValidationError as exc:
            raise RuntimeError(f"Training CSV failed validation: {exc}") from exc

        df_train = df_train.dropna(subset=["question", "tag"]).copy()
        df_train["question"] = df_train["question"].map(lambda value: normalized_text(clean_text(value)))
        df_train = normalize_question_tag_dataframe(df_train)
        df_train = df_train[(df_train["question"] != "") & (df_train["tag"] != "")]

        logger.info("Rows: %d | Tags: %d", len(df_train), validation.num_tags)
        logger.info("Top labels:\n%s", df_train["tag"].value_counts().head(10).to_string())
        return df_train

    def _select_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def generate_embeddings(self, questions: list[str]) -> np.ndarray:
        self.device = self._select_device()
        logger.info("Embedding model: %s", self.embedding_model_name)
        logger.info("Device: %s", self.device)

        self.embedding_model = get_shared_embedding_model(self.embedding_model_name)
        questions_to_encode = EmbeddingTextConfig.format_queries_batch(questions)
        batch_size = 128 if self.device == "cuda" else 32

        embeddings = self.embedding_model.encode(
            questions_to_encode,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size,
        )
        logger.info("Embeddings shape: %s", embeddings.shape)
        return embeddings

    @staticmethod
    def _split_indices(df_train: pd.DataFrame, tag_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tag_counts = df_train["tag"].value_counts()
        rare_tags = tag_counts[tag_counts < 2].index
        all_idx = np.arange(len(df_train))

        if len(rare_tags) == 0:
            return train_test_split(all_idx, test_size=0.2, random_state=42, stratify=tag_labels)

        rare_mask = df_train["tag"].isin(rare_tags).to_numpy()
        non_rare_idx = all_idx[~rare_mask]
        rare_idx = all_idx[rare_mask]
        if len(non_rare_idx) == 0:
            raise ValueError("Every tag has fewer than 2 samples; add more rows before training.")

        train_idx_nr, val_idx = train_test_split(
            non_rare_idx,
            test_size=0.2,
            random_state=42,
            stratify=tag_labels[non_rare_idx],
        )
        train_idx = np.concatenate([train_idx_nr, rare_idx])
        logger.warning("Forced %d singleton-tag rows into train; validation excludes those tags.", len(rare_idx))
        return train_idx, val_idx

    def train(
        self,
        df_train: pd.DataFrame,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 0.001,
        patience: int = 5,
    ) -> UnifiedTagClassifier:
        df_train = normalize_question_tag_dataframe(df_train).reset_index(drop=True)
        tag_labels = self.tag_encoder.fit_transform(df_train["tag"].values)
        num_tags = len(self.tag_encoder.classes_)

        if num_tags < 2:
            raise ValueError("Need at least two tag classes to train a classifier.")

        logger.info("Training classifier for %d tags", num_tags)
        embeddings = self.generate_embeddings(df_train["question"].tolist())

        train_idx, val_idx = self._split_indices(df_train, tag_labels)
        x_emb_train = embeddings[train_idx]
        x_emb_val = embeddings[val_idx]
        y_train = tag_labels[train_idx]
        y_val = tag_labels[val_idx]
        df_train_split = df_train.iloc[train_idx]
        df_val_split = df_train.iloc[val_idx]

        logger.info("Train rows: %d | Val rows: %d", len(y_train), len(y_val))

        if self.skip_patterns:
            logger.info("Pattern features disabled")
            tag_patterns: dict[str, Any] = {}
            tags_sorted: list[str] = []
            self._train_derived_ngrams_json = None
            x_pat_train = np.zeros((len(y_train), 0), dtype=np.float32)
            x_pat_val = np.zeros((len(y_val), 0), dtype=np.float32)
        else:
            logger.info("Extracting train-only n-grams with top_k=%d", self.ngram_top_k)
            ngrams_json = extract_ngrams_from_dataframe(df_train_split, top_k=self.ngram_top_k)
            self._train_derived_ngrams_json = ngrams_json
            tag_patterns, stats = build_filtered_tag_patterns(ngrams_json)
            tags_sorted = sorted(tag_patterns["tags"].keys())
            logger.info(
                "Pattern n-grams: uni=%d bi=%d tri=%d four=%d five=%d",
                stats["unigrams_total"],
                stats["bigrams_total"],
                stats["trigrams_total"],
                stats["fourgrams_total"],
                stats["fivegrams_total"],
            )
            x_pat_train = compute_pattern_matrix(df_train_split["question"].tolist(), tag_patterns, tags_sorted)
            x_pat_val = compute_pattern_matrix(df_val_split["question"].tolist(), tag_patterns, tags_sorted)

        self.tag_patterns = tag_patterns
        self.tags_sorted = tags_sorted

        if self.skip_patterns or x_pat_train.shape[1] == 0:
            pattern_dim = 0
            self.pattern_mean = np.zeros((1, 0), dtype=np.float32)
            self.pattern_std = np.ones((1, 0), dtype=np.float32)
        else:
            self.pattern_mean, self.pattern_std = fit_normalizer(x_pat_train)
            x_pat_train = transform_patterns(x_pat_train, self.pattern_mean, self.pattern_std)
            x_pat_val = transform_patterns(x_pat_val, self.pattern_mean, self.pattern_std)
            pattern_dim = x_pat_train.shape[1]

        train_loader = DataLoader(TagDataset(x_emb_train, x_pat_train, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TagDataset(x_emb_val, x_pat_val, y_val), batch_size=batch_size, shuffle=False)

        model = UnifiedTagClassifier(
            embedding_dim=embeddings.shape[1],
            pattern_dim=pattern_dim,
            num_tags=num_tags,
            dropout=0.2,
        ).to(self.device)

        total_params = sum(p.numel() for p in model.parameters())
        logger.info("Embedding dim: %d | Pattern dim: %d | Trainable params: %d", embeddings.shape[1], pattern_dim, total_params)

        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

        best_val_loss = float("inf")
        best_state = None
        best_metrics = {"top1": 0.0, "top3": 0.0, "macro_f1": 0.0, "epoch": 0}
        patience_counter = 0
        stopped_early = False

        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for emb, pat, labels_batch in train_loader:
                emb = emb.to(self.device)
                pat = pat.to(self.device)
                labels_batch = labels_batch.to(self.device)

                optimizer.zero_grad()
                outputs = model(emb, pat if pattern_dim > 0 else None)
                loss = criterion(outputs, labels_batch)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_correct += outputs.argmax(dim=1).eq(labels_batch).sum().item()
                train_total += labels_batch.size(0)

            model.eval()
            val_loss = 0.0
            all_preds: list[int] = []
            all_labels: list[int] = []
            top3_correct = 0
            val_total = 0

            with torch.no_grad():
                for emb, pat, labels_batch in val_loader:
                    emb = emb.to(self.device)
                    pat = pat.to(self.device)
                    labels_batch = labels_batch.to(self.device)

                    outputs = model(emb, pat if pattern_dim > 0 else None)
                    val_loss += criterion(outputs, labels_batch).item()
                    top_k = min(3, outputs.size(1))
                    top_idx = outputs.topk(top_k, dim=1).indices
                    top3_correct += (top_idx == labels_batch.unsqueeze(1)).any(dim=1).sum().item()
                    preds = outputs.argmax(dim=1)
                    all_preds.extend(preds.cpu().tolist())
                    all_labels.extend(labels_batch.cpu().tolist())
                    val_total += labels_batch.size(0)

            avg_train_loss = train_loss / max(len(train_loader), 1)
            avg_val_loss = val_loss / max(len(val_loader), 1)
            train_acc = 100.0 * train_correct / max(train_total, 1)
            val_acc = 100.0 * sum(p == l for p, l in zip(all_preds, all_labels)) / max(val_total, 1)
            top3_acc = 100.0 * top3_correct / max(val_total, 1)
            macro_f1 = 100.0 * f1_score(all_labels, all_preds, average="macro", zero_division=0)
            scheduler.step(avg_val_loss)

            is_best = avg_val_loss < best_val_loss
            if is_best:
                best_val_loss = avg_val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = {"top1": val_acc, "top3": top3_acc, "macro_f1": macro_f1, "epoch": epoch + 1}
                patience_counter = 0
            else:
                patience_counter += 1

            marker = " <- best" if is_best else ""
            logger.info(
                "Epoch %d/%d TrainLoss=%.4f TrainAcc=%.2f%% | ValLoss=%.4f Top1=%.2f%% Top3=%.2f%% MacroF1=%.2f%s",
                epoch + 1,
                epochs,
                avg_train_loss,
                train_acc,
                avg_val_loss,
                val_acc,
                top3_acc,
                macro_f1,
                marker,
            )

            if patience_counter >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                stopped_early = True
                break

        if best_state is None:
            raise RuntimeError("Training did not complete any epoch.")

        model.load_state_dict(best_state)
        self.trained_epochs = epoch + 1
        self.best_epoch = int(best_metrics["epoch"])
        self.best_val_acc = float(best_metrics["top1"])
        self.best_top3 = float(best_metrics["top3"])
        self.best_macro_f1 = float(best_metrics["macro_f1"])
        self.early_stopped = stopped_early
        self.pattern_dim = pattern_dim

        logger.info(
            "Best epoch %d: Top1=%.2f%% Top3=%.2f%% MacroF1=%.2f",
            self.best_epoch,
            self.best_val_acc,
            self.best_top3,
            self.best_macro_f1,
        )
        return model

    def save_model(self, model: UnifiedTagClassifier, output_dir: Path, fingerprint: str | None = None) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model_file = output_dir / "unified_tag_classifier.pth"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "tag_encoder_classes": self.tag_encoder.classes_.tolist(),
                "tags_sorted_for_patterns": list(getattr(self, "tags_sorted", [])),
                "pattern_mean": None if self.skip_patterns else self.pattern_mean.tolist(),
                "pattern_std": None if self.skip_patterns else self.pattern_std.tolist(),
                "embedding_model": self.embedding_model_name,
                "num_tags": len(self.tag_encoder.classes_),
                "pattern_dim": int(getattr(self, "pattern_dim", 0)),
                "skip_patterns": self.skip_patterns,
                "featurizer_version": "idf_weighted_signature_coverage_v1",
                "trained_epochs": self.trained_epochs,
                "best_epoch": self.best_epoch,
                "best_val_acc": self.best_val_acc,
                "best_top3": self.best_top3,
                "best_macro_f1": self.best_macro_f1,
                "early_stopped": self.early_stopped,
                **EmbeddingTextConfig.get_metadata(),
            },
            model_file,
        )

        ngrams_sidecar = output_dir / "unified_tag_classifier_ngrams.json"
        train_ngrams = getattr(self, "_train_derived_ngrams_json", None)
        if train_ngrams is not None:
            with ngrams_sidecar.open("w", encoding="utf-8") as handle:
                json.dump(train_ngrams, handle, indent=2, ensure_ascii=False)

        metadata = {
            "model_type": "tag_classifier",
            "embedding_model": self.embedding_model_name,
            "num_tags": len(self.tag_encoder.classes_),
            "pattern_dim": int(getattr(self, "pattern_dim", 0)),
            "tags": self.tag_encoder.classes_.tolist(),
            "trained_epochs": self.trained_epochs,
            "best_epoch": self.best_epoch,
            "best_val_acc": float(self.best_val_acc),
            "best_top3": float(self.best_top3),
            "best_macro_f1": float(self.best_macro_f1),
            "early_stopped": self.early_stopped,
            "fingerprint": fingerprint,
            "created_at": datetime.now().isoformat(),
            **EmbeddingTextConfig.get_metadata(),
        }
        with (output_dir / "unified_tag_classifier_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False)

        logger.info("Saved model to %s", model_file)


UnifiedTagClassifierTrainer = TagClassifierTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train a neural tag classifier")
    parser.add_argument("--data", default=str(TRAIN_CSV), help="CSV with question,tag columns")
    parser.add_argument("--models", default=str(CLASSIFIER_DIR), help="Output directory for model artifacts")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="SentenceTransformer backbone")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience")
    parser.add_argument("--ngram-top-k", type=int, default=20, help="Top train-only n-grams per tag")
    parser.add_argument("--skip-patterns", action="store_true", help="Embedding-only ablation")
    parser.add_argument("--force", action="store_true", help="Retrain even if cached artifact fingerprint matches")
    return parser.parse_args()


def main():
    args = parse_args()
    train_csv = resolve_project_path(args.data, TRAIN_CSV)
    models_dir = resolve_project_path(args.models, CLASSIFIER_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)

    trainer = TagClassifierTrainer(
        train_csv=train_csv,
        embedding_model=args.embedding_model,
        skip_patterns=args.skip_patterns,
        ngram_top_k=args.ngram_top_k,
    )
    df_train = trainer.load_data()

    cache_extra = json.dumps(
        {
            "embedding_model": args.embedding_model,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "patience": args.patience,
            "ngram_top_k": args.ngram_top_k,
            "skip_patterns": args.skip_patterns,
            "embedding_text_config": EmbeddingTextConfig.get_cache_key(),
        },
        sort_keys=True,
    )
    fingerprint = compute_fingerprint(
        [train_csv, ROOT_DIR / "neural_tag_classifier" / "featurizer" / "feature_filter.py"],
        cache_extra,
    )

    metadata_file = models_dir / "unified_tag_classifier_metadata.json"
    model_file = models_dir / "unified_tag_classifier.pth"
    if not args.force and metadata_file.exists() and model_file.exists():
        try:
            existing = json.loads(metadata_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if existing.get("fingerprint") == fingerprint:
            print("Training skipped; cached model fingerprint matches.")
            print(f"Model: {model_file}")
            print(f"Best val accuracy: {(existing.get('best_val_acc') or 0.0):.2f}%")
            return

    start = time.time()
    model = trainer.train(
        df_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
    )
    trainer.save_model(model, models_dir, fingerprint=fingerprint)
    elapsed = time.time() - start

    print("\nTraining complete")
    print(f"Rows: {len(df_train)}")
    print(f"Tags: {df_train['tag'].nunique()}")
    print(f"Best epoch: {trainer.best_epoch}")
    print(f"Best val accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Best val top-3: {trainer.best_top3:.2f}%")
    print(f"Model: {models_dir / 'unified_tag_classifier.pth'}")
    print(f"Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
