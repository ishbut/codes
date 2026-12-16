"""Interface for regional anomaly detection on a shared test split."""
from abc import ABC, abstractmethod
from importlib import import_module

import numpy as np


class RegionalMethod(ABC):
    @abstractmethod
    def __init__(self, model_params, bus_map, batch_size, device):
        """Configure the model and region order without access to labels."""

    @abstractmethod
    def load(self, checkpoint):
        """Restore the selected weights for inference."""

    @abstractmethod
    def regional_scores(self, inputs: np.ndarray) -> np.ndarray:
        """Return one anomaly score per region and time step, shape [region, time]."""


def build_method(config, device):
    """Resolve the adapter specified by a trusted experiment configuration."""
    module, name = config["method"]["adapter"].split(":")
    adapter = getattr(import_module(module), name)
    if not isinstance(adapter, type) or not issubclass(adapter, RegionalMethod):
        raise TypeError(f"{name} must implement RegionalMethod")
    return adapter(config["model"], config["bus_map"], config["batch_size"], device)
