"""Temporal encoder and decoder used by conditional-graph MSTFD."""

from dataclasses import dataclass, fields
from typing import Mapping, Optional, Tuple

from torch import nn

from src.models.mstfd_layers import (
    AttentionLayer,
    Decoder,
    DecoderLayer,
    Encoder,
    EncoderLayer,
)
from src.models.mstfd_multiscale import (
    MultiScaleSampling,
    PatchEmbedding,
    PositionalEmbedding,
)


@dataclass(frozen=True)
class MSTFDConfig:
    seq_len: int = 32
    patch_len: int = 4
    ms_kernels: Tuple[int, ...] = (16, 8)
    ms_method: str = "average_pooling"
    e_layers: int = 2
    d_layers: int = 2
    n_heads: int = 3
    attn_dropout: float = 0.1
    proj_dropout: float = 0.1
    d_model: int = 128
    d_ff: Optional[int] = None
    ff_dropout: float = 0.1
    norm: str = "layernorm"
    activation: str = "gelu"
    spatial_mode: str = "none"
    patch_dropout: float = 0.0

    @classmethod
    def from_mapping(cls, params: Mapping):
        allowed = {field.name for field in fields(cls)}
        # epsilon was present in the source JSON but was never used by the model.
        unknown = set(params) - allowed - {"epsilon"}
        if unknown:
            raise ValueError(f"Unknown MSTFD model parameters: {sorted(unknown)}")
        values = {key: value for key, value in params.items() if key in allowed}
        if "ms_kernels" in values:
            values["ms_kernels"] = tuple(values["ms_kernels"])
        config = cls(**values)
        config.validate()
        return config

    def validate(self):
        if self.seq_len < 2 or self.patch_len < 1 or self.patch_len > self.seq_len:
            raise ValueError("MSTFD requires 1 <= patch_len <= seq_len and seq_len >= 2")
        if not self.ms_kernels or any(kernel < 1 for kernel in self.ms_kernels):
            raise ValueError("ms_kernels must contain positive integers")
        if any(
            left <= right
            for left, right in zip(self.ms_kernels, self.ms_kernels[1:])
        ):
            raise ValueError("ms_kernels must be ordered from coarse to fine")
        if not 1 < self.ms_kernels[0] <= self.seq_len:
            raise ValueError("ms_kernels must downsample the configured sequence")
        if self.ms_method not in {"average_pooling", "interval_sampling"}:
            raise ValueError("Unsupported MSTFD ms_method")
        if min(self.e_layers, self.d_layers, self.n_heads, self.d_model) < 1:
            raise ValueError("Transformer dimensions and layer counts must be positive")
        if self.n_heads > self.d_model:
            raise ValueError("n_heads cannot exceed d_model")
        if self.d_ff is not None and self.d_ff < 1:
            raise ValueError("d_ff must be positive")
        if self.norm not in {"layernorm", "batchnorm"}:
            raise ValueError("norm must be layernorm or batchnorm")
        if self.activation not in {"relu", "gelu"}:
            raise ValueError("activation must be relu or gelu")
        for dropout in (
            self.attn_dropout,
            self.proj_dropout,
            self.ff_dropout,
            self.patch_dropout,
        ):
            if not 0.0 <= dropout < 1.0:
                raise ValueError("MSTFD dropout values must lie in [0, 1)")


class MSTFDModel(nn.Module):
    """Shared multi-scale temporal layers."""

    def __init__(self, config: MSTFDConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.sampling = MultiScaleSampling(config.ms_kernels, config.ms_method)
        self.patch_embedding = PatchEmbedding(
            config.d_model, config.patch_len, dropout=config.patch_dropout
        )
        self.position_embedding = PositionalEmbedding(config.d_model)
        self.time_lengths = self.sampling.lengths(config.seq_len)
        self.patch_lengths = [
            self.patch_embedding.patch_count(length) for length in self.time_lengths
        ]
        self.register_buffer(
            "scale_independence_mask",
            self.sampling.scale_independence_mask(self.patch_lengths),
            persistent=False,
        )
        self.register_buffer(
            "next_scale_mask",
            self.sampling.next_scale_mask(self.patch_lengths),
            persistent=False,
        )
        feed_forward_dim = config.d_ff or 4 * config.d_model

        def attention():
            return AttentionLayer(
                config.d_model,
                config.n_heads,
                config.attn_dropout,
                config.proj_dropout,
            )

        self.encoder = Encoder(
            [
                EncoderLayer(
                    attention(),
                    config.d_model,
                    feed_forward_dim,
                    config.norm,
                    config.ff_dropout,
                    config.activation,
                )
                for _ in range(config.e_layers)
            ],
            nn.LayerNorm(config.d_model),
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    attention(),
                    attention(),
                    config.d_model,
                    feed_forward_dim,
                    config.norm,
                    config.ff_dropout,
                    config.activation,
                )
                for _ in range(config.d_layers)
            ],
            nn.LayerNorm(config.d_model),
            nn.Sequential(
                nn.Linear(config.d_model, config.patch_len), nn.Flatten(-2)
            ),
        )

    def decode_hidden(self, decoded_context, graph_context):
        """Return the final decoder representation before reconstruction."""
        hidden, _, _ = self.decoder.hidden(
            decoded_context, graph_context, self.next_scale_mask
        )
        return hidden
