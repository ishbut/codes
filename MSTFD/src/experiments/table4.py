"""Run a configured method on the two Table IV test systems."""
import json

from src.data.loader import load_test_data
from src.eval.regional import evaluate_regions
from src.methods.base_method import build_method


def evaluate(root, config_path, device):
    config = json.loads(config_path.read_text())
    system = config_path.stem
    data = load_test_data(root / "data" / f"{system}.npz", config["bus_map"])
    method = build_method(config, device)
    method.load(root / "weights" / f"{system}.pt")
    scores = method.regional_scores(data.inputs)
    metrics = evaluate_regions(data.labels, scores)
    return {"System": system.upper(), "Method": config["method"]["name"], **metrics}


def save_results(output, rows):
    output.mkdir(exist_ok=True)
    path = output / "table4.json"
    index = 1
    while path.exists():
        index += 1
        path = output / f"table4_{index:03d}.json"
    with path.open("x") as handle:
        json.dump(rows, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path
