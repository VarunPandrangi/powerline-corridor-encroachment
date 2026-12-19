import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.inference import load_input_tensors, predict, resolve_threshold
from src.model import load_checkpoint_model
from train import MetricTracker, validation_threshold


class DecisionTests(unittest.TestCase):
    def test_validation_picks_inclusive_cutoff_and_test_keeps_it(self):
        tracker = MetricTracker()
        tracker.update(torch.tensor([-3., -1., 0.]), torch.tensor([0., 1., 1.]), .3)
        metrics = tracker.compute(None)
        self.assertEqual(metrics["f1"], 1.)
        self.assertLess(metrics["threshold"], .5)
        self.assertEqual(tracker.compute(.5)["threshold"], .5)
        self.assertLess(tracker.compute(.5)["f1"], 1.)

    def test_checkpoint_and_override_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "test.pt"
            torch.save({"model_state": {}, "threshold": .5}, target)
            with patch("src.model.TerraMindEncroachmentModel", return_value=torch.nn.Identity()):
                model = load_checkpoint_model(target, "cpu")
            self.assertEqual(resolve_threshold(model), .5)
            self.assertEqual(resolve_threshold(model, 0), 0)
            self.assertEqual(resolve_threshold(object()), .3)
            self.assertEqual(predict(lambda *_: torch.tensor(0.), None, None, .5)["encroached"], 1)

    def test_invalid_inputs_do_not_produce_decisions(self):
        with self.assertRaises(ValueError):
            validation_threshold([1, 1], np.array([.1, .3]))
        with self.assertRaises(ValueError):
            resolve_threshold(object(), float("nan"))
        with self.assertRaises(ValueError):
            predict(lambda *_: torch.tensor(float("nan")), None, None)

    def test_real_sample_pairs(self):
        directory = Path(__file__).parent / "sample_input"
        images = list(directory.glob("*_s2.tif"))
        self.assertEqual(len(images), 4)
        for path in images:
            mask = path.with_name(path.name.replace("_s2", "_corridor"))
            image, corridor = load_input_tensors(path, mask, "cpu")
            self.assertEqual(tuple(image.shape), (1, 11, 224, 224))
            self.assertTrue(torch.isfinite(image).all())
            self.assertTrue(corridor.any())
