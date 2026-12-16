"""Masked P/Q reconstruction and regional residual scoring for MSTFD."""
import numpy as np
import torch

from src.data.loader import pq_indices
from src.methods.base_method import RegionalMethod
from src.models.mstfd_conditional_graph import ConditionalGraphConfig, ConditionalGraphMSTFD


class ConditionalGraphMethod(RegionalMethod):
    def __init__(self, model_params, bus_map, batch_size, device):
        self.config = ConditionalGraphConfig.from_mapping(model_params)
        self.model = ConditionalGraphMSTFD(self.config, bus_map)
        self.device = device
        self.batch_size = batch_size
        count = sum(map(len, self.model.bus_map))
        self.indices = [pq_indices(region, count) for region in self.model.bus_map]

    def load(self, checkpoint):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.to(self.device).eval()

    def _reconstruct(self, local):
        reconstructed = [torch.zeros_like(x) for x in local]
        # Each view reconstructs a disjoint subset of the P/Q measurements.
        for view in range(self.config.mask_views):
            views = torch.full((len(local[0]),), view, device=self.device)
            predictions, masks = self.model(local, views)
            for result, prediction, mask in zip(reconstructed, predictions, masks):
                result.add_(prediction * torch.cat((mask, mask), dim=-1))
        return reconstructed

    @torch.inference_mode()
    def regional_scores(self, inputs):
        length = self.config.temporal.seq_len
        if not len(inputs) or len(inputs) % length:
            raise ValueError("Test inputs must contain complete non-overlapping windows")
        windows = torch.from_numpy(inputs).reshape(-1, length, inputs.shape[1])
        batches = []
        for batch in windows.split(self.batch_size):
            values = batch.to(self.device, dtype=torch.float32)
            local = [values[..., columns] for columns in self.indices]
            predictions = self._reconstruct(local)
            errors = [(x - y).square().mean(-1).flatten() for x, y in zip(local, predictions)]
            batches.append(torch.stack(errors).cpu())
        return torch.cat(batches, dim=1).numpy().astype(np.float64)
