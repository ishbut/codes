"""Masked conditional reconstruction with a graph sublayer in the decoder.

Inputs to clients are grouped local [P..., Q...]. The server receives only
per-bus queries, point embeddings and visibility, never reconstruction targets.
This is a single-process, differentiable Split-VFL simulation.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.models.mstfd import MSTFDConfig, MSTFDModel
from src.models.mstfd_multiscale import PositionalEmbedding


@dataclass(frozen=True)
class ConditionalGraphConfig:
    temporal: MSTFDConfig
    spatial_width: int = 32
    spatial_heads: int = 2
    mask_views: int = 4
    mask_block_len: int = 4

    @classmethod
    def from_mapping(cls, params):
        params = dict(params)
        options = {key: params.pop(key) for key in (
            "spatial_width", "spatial_heads", "mask_views", "mask_block_len"
        ) if key in params}
        if params.get("spatial_mode", "none") != "none":
            raise ValueError("The original GCN must be disabled")
        params["spatial_mode"] = "none"
        result = cls(MSTFDConfig.from_mapping(params), **options)
        result.validate()
        return result

    def validate(self):
        self.temporal.validate()
        if self.temporal.norm != "layernorm" or self.temporal.spatial_mode != "none":
            raise ValueError("Use per-token layernorm and disable the original GCN")
        if min(self.spatial_width, self.spatial_heads, self.mask_block_len) < 1:
            raise ValueError("Graph dimensions and mask block length must be positive")
        if self.spatial_width % self.spatial_heads or self.mask_views < 2:
            raise ValueError("Graph width must divide into heads; use >=2 mask views")
        if self.temporal.seq_len % self.mask_block_len:
            raise ValueError("Mask blocks must divide the window length")


class MaskedTemporalBackbone(MSTFDModel):
    """Original multiscale time layers with explicit visibility embeddings."""

    def __init__(self, config):
        super().__init__(config)
        # The only reconstruction head now follows conditional graph decoding.
        self.decoder.projection = nn.Identity()
        self.visibility_projection = nn.Linear(config.patch_len, config.d_model, bias=False)

    def queries(self, masked_values, visible):
        batch, length, features = masked_values.shape
        per_feature = masked_values.transpose(1, 2).reshape(batch * features, length, 1)
        flags = visible.transpose(1, 2).reshape(batch * features, length, 1)
        embedded = []
        for values, flag in zip(self.sampling(per_feature), self.sampling(flags)):
            tokens, _ = self.patch_embedding(values.transpose(1, 2))
            flag_patches = self.patch_embedding.padding(flag.transpose(1, 2)).unfold(
                -1, self.config.patch_len, self.config.patch_len
            ).squeeze(1)
            embedded.append(tokens + self.visibility_projection(flag_patches))
        position = self.position_embedding(self.patch_lengths[-1])
        position = self.sampling.concatenate(self.sampling(position))
        encoded, _ = self.encoder(self.sampling.concatenate(embedded) + position,
                                  self.scale_independence_mask)
        scales = self.sampling.split(encoded, self.patch_lengths[:-1])
        upsampled = self.sampling.upsample(scales, self.patch_lengths)
        # Nearest upsampling alone repeats identical queries. Give each
        # reconstructed patch its own position before temporal decoding.
        context = self.sampling.concatenate([
            scale + self.position_embedding(scale.shape[1]) for scale in upsampled
        ])
        hidden = self.decode_hidden(context, context)
        fine = hidden[:, -self.patch_lengths[-1]:]
        fine = fine.repeat_interleave(self.config.patch_len, dim=1)[:, :length]
        return fine.reshape(batch, features, length, self.config.d_model)


class ConditionalClient(nn.Module):
    def __init__(self, config, buses):
        super().__init__()
        self.config, self.buses = config, tuple(buses)
        width = config.temporal.d_model
        self.point_embedding = nn.Linear(3, width)  # P, Q, visibility
        self.bus_embedding = nn.Embedding(len(buses), width)
        self.position = PositionalEmbedding(width, config.temporal.seq_len)
        self.temporal = MaskedTemporalBackbone(config.temporal)
        self.pq_projection = nn.Linear(2 * width, width)
        self.graph_norm = nn.LayerNorm(width)
        self.output_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, config.temporal.d_ff or 4 * width), nn.GELU(),
            nn.Dropout(config.temporal.ff_dropout),
            nn.Linear(config.temporal.d_ff or 4 * width, width),
            nn.Dropout(config.temporal.ff_dropout),
        )
        self.head = nn.Linear(width, 2)

    def encode(self, values, hidden):
        batch, length, features = values.shape
        nodes = len(self.buses)
        if length != self.config.temporal.seq_len or features != 2 * nodes:
            raise ValueError("Client input must be [batch, seq_len, local P then Q]")
        if hidden.shape != (batch, length, nodes) or hidden.dtype != torch.bool:
            raise ValueError("Mask must have shape [batch,time,local_bus] and bool dtype")
        visible = ~hidden
        paired = torch.stack((values[..., :nodes], values[..., nodes:]), dim=-1)
        # The only entry point for raw input. Mask BEFORE every computation.
        masked = paired.masked_fill(hidden[..., None], 0.0)
        memory = self.point_embedding(torch.cat((masked, visible[..., None].to(values.dtype)), dim=-1))
        identity = self.bus_embedding.weight[None, None]
        memory = memory + identity
        grouped = torch.cat((masked[..., 0], masked[..., 1]), dim=-1)
        flags = torch.cat((visible, visible), dim=-1).to(values.dtype)
        temporal = self.temporal.queries(grouped, flags)
        paired_time = torch.cat((temporal[:, :nodes], temporal[:, nodes:]), dim=-1)
        query = self.pq_projection(paired_time).transpose(1, 2)
        query = query + memory + self.position(length)[:, :, None]
        return query, memory, visible

    def decode(self, query, spatial):
        hidden = self.graph_norm(query + spatial)
        hidden = self.output_norm(hidden + self.feed_forward(hidden))
        paired = self.head(hidden)
        return torch.cat((paired[..., 0], paired[..., 1]), dim=-1)


class ConditionalGraphAttention(nn.Module):
    """GATv2-style a^T LeakyReLU(Wq query_i + Wk point_j), at each time.

The relation graph is learned over allowed visible nodes. Physical topology is
not imposed in this first candidate. No temporal or cross-batch mixing occurs.
"""

    def __init__(self, width, spatial_width, heads, dropout):
        super().__init__()
        self.heads, self.head_width = heads, spatial_width // heads
        self.query = nn.Linear(width, spatial_width, bias=False)
        self.key = nn.Linear(width, spatial_width, bias=False)
        self.value = nn.Linear(width, spatial_width, bias=False)
        self.attention = nn.Parameter(torch.empty(heads, self.head_width))
        nn.init.xavier_uniform_(self.attention)
        self.output = nn.Linear(spatial_width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, points, visible, allowed):
        shape = (*queries.shape[:-1], self.heads, self.head_width)
        query, key, value = (projection(x).reshape(shape) for projection, x in (
            (self.query, queries), (self.key, points), (self.value, points)
        ))
        pairs = F.leaky_relu(query.unsqueeze(3) + key.unsqueeze(2), negative_slope=0.2)
        logits = (pairs * self.attention).sum(-1).permute(0, 1, 4, 2, 3)
        support = allowed[None, None] & visible.unsqueeze(-2)
        support = support.unsqueeze(2)
        any_source = support.any(-1, keepdim=True)
        logits = logits.masked_fill(~support, -torch.inf)
        logits = torch.where(any_source, logits, torch.zeros_like(logits))
        weights = logits.softmax(-1).masked_fill(~support, 0.0)
        weights = self.dropout(weights)
        message = torch.einsum("bthij,btjhd->btihd", weights, value).flatten(-2)
        return self.output(message) * any_source[:, :, 0].to(message.dtype)


class ConditionalGraphMSTFD(nn.Module):
    def __init__(self, config, client_bus_map):
        super().__init__()
        config.validate()
        self.config = config
        self.bus_map = [tuple(buses) for _, buses in sorted(client_bus_map.items(), key=lambda p: int(p[0]))]
        buses = [bus for region in self.bus_map for bus in region]
        if not self.bus_map or any(len(region) < 2 for region in self.bus_map):
            raise ValueError("Each region needs at least two buses")
        if sorted(buses) != list(range(1, len(buses) + 1)):
            raise ValueError("Regions must partition all buses exactly once")
        self.clients = nn.ModuleList([ConditionalClient(config, buses) for buses in self.bus_map])
        self.cloud = ConditionalGraphAttention(config.temporal.d_model, config.spatial_width,
                                               config.spatial_heads, config.temporal.proj_dropout)
        allowed = ~torch.eye(len(buses), dtype=torch.bool)
        self.register_buffer("allowed", allowed, persistent=False)

    def mask(self, client, views, device):
        """Four complementary block masks; local rank balances small regions."""
        views = torch.as_tensor(views, dtype=torch.long, device=device).reshape(-1)
        if torch.any((views < 0) | (views >= self.config.mask_views)):
            raise ValueError("Mask view is out of range")
        time_block = torch.arange(self.config.temporal.seq_len, device=device) // self.config.mask_block_len
        rank = torch.arange(len(self.bus_map[client]), device=device)
        colors = (time_block[:, None] + rank[None, :]) % self.config.mask_views
        return colors[None] == views[:, None, None]

    def forward(self, local_values, views):
        if len(local_values) != len(self.clients):
            raise ValueError("One local tensor per client is required")
        hidden = [self.mask(i, views, values.device) for i, values in enumerate(local_values)]
        encoded = [client.encode(values, mask) for client, values, mask in zip(self.clients, local_values, hidden)]
        query, points, visible = [torch.cat([item[i] for item in encoded], dim=2) for i in range(3)]
        spatial = self.cloud(query, points, visible, self.allowed)
        pieces = spatial.split([len(buses) for buses in self.bus_map], dim=2)
        predictions = [client.decode(local[0], context) for client, local, context in zip(self.clients, encoded, pieces)]
        return predictions, hidden
