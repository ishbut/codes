"""Fast checks for the public inference pipeline."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.data.loader import load_test_data, pq_indices
from src.eval.regional import evaluate_regions
from src.experiments.table4 import save_results
from src.methods.base_method import build_method

ROOT = Path(__file__).resolve().parents[1]


class ReproductionTests(unittest.TestCase):
    def test_pq_order(self):
        self.assertEqual(pq_indices([3, 1], 4), [2, 0, 6, 4])

    def test_reject_misaligned_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            np.savez(path, inputs=np.zeros((3, 4)), labels=np.zeros((1, 2)))
            with self.assertRaisesRegex(ValueError, "align"):
                load_test_data(path, {"0": [1, 2]})

    def test_equal_weight_per_region(self):
        labels = np.array([[0, 0, 0, 1], [0, 1, 1, 1]])
        scores = np.array([[0, 0, 0, 1], [1, 0, 0, 0]])
        metrics = evaluate_regions(labels, scores)
        self.assertAlmostEqual(metrics["F1"], (1 + 6 / 7) / 2)
        self.assertAlmostEqual(metrics["Accuracy"], (1 + 3 / 4) / 2)
        self.assertAlmostEqual(metrics["AUC-ROC"], 0.5)

    def test_bundled_adapters_and_masks(self):
        torch.set_num_threads(1)
        for system, regions in (("ieee14", 2), ("ieee118", 4)):
            with self.subTest(system=system):
                path = ROOT / "configs/experiments/mstfd" / f"{system}.json"
                config = json.loads(path.read_text())
                data = load_test_data(ROOT / "data" / f"{system}.npz", config["bus_map"])
                method = build_method(config, torch.device("cpu"))
                method.load(ROOT / "weights" / f"{system}.pt")
                views = torch.arange(method.config.mask_views)
                for region in range(regions):
                    masks = method.model.mask(region, views, "cpu")
                    self.assertTrue(torch.all(masks.sum(dim=0) == 1))
                length = method.config.temporal.seq_len
                scores = method.regional_scores(data.inputs[:length])
                self.assertEqual(scores.shape, (regions, length))
                self.assertTrue(np.isfinite(scores).all())
                with self.assertRaisesRegex(ValueError, "complete"):
                    method.regional_scores(data.inputs[:length - 1])

    def test_preserve_previous_output(self):
        with TemporaryDirectory() as tmp:
            first = save_results(Path(tmp), [{"F1": 0.123456}])
            second = save_results(Path(tmp), [])
            self.assertNotEqual(first, second)
            self.assertEqual(json.loads(first.read_text()), [{"F1": 0.123456}])
