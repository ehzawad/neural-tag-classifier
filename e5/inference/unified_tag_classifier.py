"""Unified tag classifier — embedding MLP + raw pattern passthrough + linear head.

Architecture (codex's bonus ablation, picked for this branch):

    embedding: 1024 -> 512 -> 256   (LN + ReLU + Dropout per layer)
    pattern:   RAW 2270 (no MLP, no LayerNorm, no Dropout)
    head:      cat[256, pattern_dim] -> num_tags  (direct Linear, no fusion MLP)

Under `--skip-patterns` (pattern_dim=0) the model collapses to an
embedding-only baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedTagClassifier(nn.Module):
    """Two-MLP-layer embedding branch + raw pattern features + linear head."""

    def __init__(self, embedding_dim=1024, pattern_dim=2270, num_tags=454, dropout=0.2):
        super().__init__()
        self.pattern_dim = int(pattern_dim)

        # Embedding branch
        self.emb_fc1 = nn.Linear(embedding_dim, 512)
        self.emb_ln1 = nn.LayerNorm(512)
        self.emb_fc2 = nn.Linear(512, 256)
        self.emb_ln2 = nn.LayerNorm(256)

        # Linear head over [emb_features, raw_patterns]
        head_input_dim = 256 + self.pattern_dim
        self.output = nn.Linear(head_input_dim, num_tags)

        self.dropout = nn.Dropout(dropout)

    def forward(self, embeddings, patterns=None):
        emb = F.relu(self.emb_ln1(self.emb_fc1(embeddings)))
        emb = self.dropout(emb)
        emb = F.relu(self.emb_ln2(self.emb_fc2(emb)))
        emb = self.dropout(emb)

        if self.pattern_dim > 0 and patterns is not None:
            combined = torch.cat([emb, patterns], dim=1)
        else:
            combined = emb

        return self.output(combined)
