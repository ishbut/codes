"""Load the preprocessed P/Q measurements and regional test labels."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TestData:
    inputs: np.ndarray  # [time, P1 ... Pn, Q1 ... Qn]
    labels: np.ndarray  # [region, time], in numeric region order


def load_test_data(path, bus_map):
    with np.load(path, allow_pickle=False) as archive:
        inputs, labels = archive["inputs"], archive["labels"]
    buses = [bus for region in bus_map.values() for bus in region]
    if sorted(buses) != list(range(1, len(buses) + 1)):
        raise ValueError("Regions must partition the buses exactly once")
    if set(bus_map) != {str(i) for i in range(len(bus_map))}:
        raise ValueError("Region IDs must match the label rows starting at zero")
    if inputs.ndim != 2 or not len(inputs) or inputs.shape[1] != 2 * len(buses):
        raise ValueError(f"Expected two measurement channels per bus in {path}")
    if labels.shape != (len(bus_map), len(inputs)):
        raise ValueError(f"Regional labels do not align with the inputs in {path}")
    if not np.isfinite(inputs).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Expected finite measurements and binary labels in {path}")
    return TestData(inputs, labels)


def pq_indices(region, bus_count):
    """Map one-based bus IDs to the corresponding P columns, then Q columns."""
    active = [bus - 1 for bus in region]
    return active + [column + bus_count for column in active]
