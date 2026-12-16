"""Reproduce the two MSTFD rows in Table IV."""
from pathlib import Path

import torch

from src.eval.regional import METRICS
from src.experiments.table4 import evaluate, save_results

ROOT = Path(__file__).resolve().parent


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    configs = ROOT / "configs/experiments/mstfd"
    print("System   Method  " + "  ".join(METRICS), flush=True)
    rows = []
    for system in ("ieee14", "ieee118"):
        row = evaluate(ROOT, configs / f"{system}.json", device)
        values = "  ".join(f"{row[key]:.4f}" for key in METRICS)
        print(f"{row['System']:8} {row['Method']:7} {values}", flush=True)
        rows.append(row)
    print(save_results(ROOT / "results", rows))


if __name__ == "__main__":
    main()
