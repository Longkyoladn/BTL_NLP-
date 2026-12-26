"""Sentence scoring with randomly initialized embeddings, BiLSTM and attention."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .structural import FEATURE_COUNT
from .tokenizer import PAD_ID


class BiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 64,
        dropout: float = 0.2,
        *,
        use_structural_features: bool = False,
    ) -> None:
        super().__init__()
        if type(use_structural_features) is not bool:
            raise ValueError("use_structural_features must be a boolean")
        self.use_structural_features = use_structural_features
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        input_size = embedding_dim + (FEATURE_COUNT if use_structural_features else 0)
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        state_dim = 2 * hidden_size
        self.attention_projection = nn.Linear(state_dim, state_dim)
        self.attention_score = nn.Linear(state_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * state_dim, 1)

    def forward(
        self,
        token_ids: Tensor,
        token_mask: Tensor,
        sentence_mask: Tensor,
        structural_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return logits and attention weights, both [batch, sentences]."""
        if token_ids.ndim != 3 or any(size == 0 for size in token_ids.shape):
            raise ValueError("token_ids must have nonempty [batch, sentences, tokens] dimensions")
        if (
            token_mask.shape != token_ids.shape
            or sentence_mask.shape != token_ids.shape[:2]
            or token_mask.dtype != torch.bool
            or sentence_mask.dtype != torch.bool
        ):
            raise ValueError("Expected Boolean token and sentence masks aligned with token_ids")

        token_mask = token_mask & sentence_mask.unsqueeze(-1)
        lengths = token_mask.sum(dim=-1)
        valid = lengths > 0
        embedded = self.embedding(token_ids.masked_fill(~token_mask, PAD_ID))
        pooled = (embedded * token_mask.unsqueeze(-1)).sum(dim=2) / lengths.clamp_min(1).unsqueeze(
            -1
        )
        if self.use_structural_features != (structural_features is not None):
            raise ValueError("Structural feature inputs must match the model configuration")
        if structural_features is not None:
            if structural_features.shape != (*valid.shape, FEATURE_COUNT):
                raise ValueError("Expected structural features aligned with sentences")
            pooled = torch.cat((pooled, structural_features.to(pooled)), dim=-1)

        # Packing assumes a valid prefix. Move real sentences ahead of any empty slots.
        sentence_count = token_ids.size(1)
        positions = torch.arange(sentence_count, device=token_ids.device).expand_as(valid)
        order = (positions + (~valid) * sentence_count).argsort(dim=1)
        compact = pooled.gather(1, order.unsqueeze(-1).expand_as(pooled))
        # Empty rows get one dummy zero vector, which is masked after unpacking.
        packed = pack_padded_sequence(
            compact, valid.sum(dim=1).clamp_min(1).cpu(), batch_first=True, enforce_sorted=False
        )
        packed_states, _ = self.lstm(packed)
        compact_states, _ = pad_packed_sequence(
            packed_states, batch_first=True, total_length=sentence_count
        )
        hidden = compact_states.scatter(
            1, order.unsqueeze(-1).expand_as(compact_states), compact_states
        )
        hidden = hidden.masked_fill(~valid.unsqueeze(-1), 0.0)

        scores = self.attention_score(self.attention_projection(hidden).tanh()).squeeze(-1)
        masked_scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        attention = masked_scores.softmax(dim=1).masked_fill(~valid, 0.0)
        context = (hidden * attention.unsqueeze(-1)).sum(dim=1, keepdim=True)
        combined = torch.cat((hidden, context.expand_as(hidden)), dim=-1)
        logits = self.classifier(self.dropout(combined)).squeeze(-1).masked_fill(~valid, 0.0)
        return logits, attention
