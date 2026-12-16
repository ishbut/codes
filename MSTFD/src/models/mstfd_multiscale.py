"""Sampling, masks, and patch embeddings for MSTFD."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiScaleSampling(nn.Module):
    def __init__(self, kernels, method):
        super().__init__()
        self.kernels = tuple(int(kernel) for kernel in kernels)
        self.method = method

    def forward(self, values):
        values = values.transpose(1, 2)
        sampled = []
        for kernel in self.kernels:
            padded = F.pad(values, (0, kernel - 1), mode="replicate")
            windows = padded.unfold(-1, kernel, kernel)
            if self.method == "average_pooling":
                sampled.append(windows.mean(dim=-1).transpose(1, 2))
            else:
                sampled.append(windows[..., 0].transpose(1, 2))
        return sampled

    def lengths(self, sequence_length):
        # Right replication padding gives ceil(sequence_length / kernel).
        return [math.ceil(sequence_length / kernel) for kernel in self.kernels] + [
            sequence_length
        ]

    @staticmethod
    def concatenate(values):
        return torch.cat(values, dim=1)

    @staticmethod
    def split(values, lengths):
        return list(torch.split(values, lengths, dim=1))

    @staticmethod
    def upsample(values, lengths):
        return [
            F.interpolate(
                values[index].transpose(1, 2),
                size=lengths[index + 1],
                mode="nearest",
            ).transpose(1, 2)
            for index in range(len(lengths) - 1)
        ]

    @staticmethod
    def scale_independence_mask(lengths):
        scales = torch.cat(
            [torch.full((length,), index) for index, length in enumerate(lengths[:-1])]
        )
        return (scales[:, None] != scales[None, :])[None, None]

    @staticmethod
    def next_scale_mask(lengths):
        scales = torch.cat(
            [torch.full((length,), index) for index, length in enumerate(lengths[1:])]
        )
        return (scales[:, None] < scales[None, :])[None, None]


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_length=5000):
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32)[:, None]
        frequencies = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        embedding = torch.zeros((max_length, d_model), dtype=torch.float32)
        embedding[:, 0::2] = torch.sin(position * frequencies)
        embedding[:, 1::2] = torch.cos(
            position * frequencies[: embedding[:, 1::2].shape[1]]
        )
        self.register_buffer("embedding", embedding[None], persistent=False)

    def forward(self, length):
        if length > self.embedding.shape[1]:
            raise ValueError(f"Positional embedding length {length} exceeds capacity")
        return self.embedding[:, :length]


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_length, dropout=0.0):
        super().__init__()
        self.patch_length = patch_length
        self.padding = nn.ReplicationPad1d((0, patch_length - 1))
        self.value_projection = nn.Linear(patch_length, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def patch_count(self, length):
        return math.ceil(length / self.patch_length)

    def forward(self, values):
        # Input is [batch * feature, 1, time].
        patches = self.padding(values).unfold(-1, self.patch_length, self.patch_length)
        patches = patches.reshape(-1, patches.shape[2], self.patch_length)
        return self.dropout(self.value_projection(patches)), patches
