"""Attention and Transformer blocks used by MSTFD."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        scores = torch.matmul(query, key) / math.sqrt(query.shape[-1])
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(mask, -torch.inf)
            else:
                scores = scores + mask
        weights = self.dropout(F.softmax(scores, dim=-1))
        return torch.matmul(weights, value).contiguous(), weights


class AttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, attention_dropout=0.0, projection_dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        width = self.head_dim * n_heads
        self.query_projection = nn.Linear(d_model, width)
        self.key_projection = nn.Linear(d_model, width)
        self.value_projection = nn.Linear(d_model, width)
        self.attention = ScaledDotProductAttention(attention_dropout)
        self.output_projection = nn.Sequential(
            nn.Linear(width, d_model), nn.Dropout(projection_dropout)
        )

    def forward(self, query, key, value, mask=None):
        batch_size = query.shape[0]
        q = self.query_projection(query).view(
            batch_size, -1, self.n_heads, self.head_dim
        ).permute(0, 2, 1, 3)
        k = self.key_projection(key).view(
            batch_size, -1, self.n_heads, self.head_dim
        ).permute(0, 2, 3, 1)
        v = self.value_projection(value).view(
            batch_size, -1, self.n_heads, self.head_dim
        ).permute(0, 2, 1, 3)
        output, weights = self.attention(q, k, v, mask)
        output = output.permute(0, 2, 1, 3).contiguous().view(
            batch_size, -1, self.n_heads * self.head_dim
        )
        return self.output_projection(output), weights.mean(dim=1)


def _normalization(d_model, kind):
    if "batch" in kind.lower():
        return _BatchNormSequence(d_model)
    return nn.LayerNorm(d_model)


class _BatchNormSequence(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(d_model)

    def forward(self, values):
        return self.batch_norm(values.transpose(1, 2)).transpose(1, 2)


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, norm, dropout, activation):
        super().__init__()
        self.attention = attention
        self.feed_forward_in = nn.Conv1d(d_model, d_ff, 1)
        self.feed_forward_out = nn.Conv1d(d_ff, d_model, 1)
        self.norm1 = _normalization(d_model, norm)
        self.norm2 = _normalization(d_model, norm)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, values, mask=None):
        update, weights = self.attention(values, values, values, mask)
        values = self.norm1(values + self.dropout(update))
        # The second norm1 call is part of the source model's encoder block.
        residual = values = self.norm1(values)
        update = self.dropout(
            self.activation(self.feed_forward_in(residual.transpose(1, 2)))
        )
        update = self.dropout(self.feed_forward_out(update).transpose(1, 2))
        return self.norm2(values + update), weights


class Encoder(nn.Module):
    def __init__(self, layers, norm):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm

    def forward(self, values, mask=None):
        weights = None
        for layer in self.layers:
            values, weights = layer(values, mask)
        return self.norm(values), weights


class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff, norm, dropout, activation):
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feed_forward_in = nn.Conv1d(d_model, d_ff, 1)
        self.feed_forward_out = nn.Conv1d(d_ff, d_model, 1)
        self.norm1 = _normalization(d_model, norm)
        self.norm2 = _normalization(d_model, norm)
        self.norm3 = _normalization(d_model, norm)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, values, context, self_mask=None, cross_mask=None):
        update, self_weights = self.self_attention(
            values, values, values, self_mask
        )
        values = self.norm1(values + self.dropout(update))
        update, cross_weights = self.cross_attention(
            values, context, context, cross_mask
        )
        values = self.norm2(values + self.dropout(update))
        update = self.dropout(
            self.activation(self.feed_forward_in(values.transpose(1, 2)))
        )
        update = self.dropout(self.feed_forward_out(update).transpose(1, 2))
        return self.norm3(values + update), self_weights, cross_weights


class Decoder(nn.Module):
    def __init__(self, layers, norm, projection):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm
        self.projection = projection

    def hidden(self, values, context, self_mask=None, cross_mask=None):
        """Return the decoder representation before the reconstruction head."""
        self_weights = cross_weights = None
        for layer in self.layers:
            values, self_weights, cross_weights = layer(
                values, context, self_mask, cross_mask
            )
        return self.norm(values), self_weights, cross_weights

    def forward(self, values, context, self_mask=None, cross_mask=None):
        values, self_weights, cross_weights = self.hidden(
            values, context, self_mask, cross_mask
        )
        return self.projection(values), self_weights, cross_weights
