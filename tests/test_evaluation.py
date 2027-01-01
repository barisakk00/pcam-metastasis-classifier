from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcam_classifier.evaluation import binary_metrics, evaluate_validation
from pcam_classifier.model import BaselineCNN


class EvaluationTests(unittest.TestCase):
    def test_known_confusion_counts_and_ranking_metrics(self):
        metrics = binary_metrics(np.array([0, 0, 1, 1]), np.array([-2.0, 1.0, -1.0, 2.0]))
        for name in ("tn", "fp", "fn", "tp"):
            self.assertEqual(metrics[name], 1)
        for name in ("accuracy", "precision", "recall", "specificity", "f1"):
            self.assertEqual(metrics[name], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.75)
        self.assertAlmostEqual(metrics["pr_auc"], 19 / 24)
        self.assertAlmostEqual(metrics["average_precision"], 5 / 6)

    def test_zero_logit_is_positive_and_no_positive_predictions_are_supported(self):
        labels = np.array([0, 0, 1, 1])
        tie = binary_metrics(labels, np.zeros(4))
        self.assertEqual((tie["tp"], tie["fp"]), (2, 2))
        self.assertEqual(tie["roc_auc"], 0.5)
        negative = binary_metrics(labels, np.array([-4.0, -3.0, -2.0, -1.0]))
        self.assertEqual(negative["precision"], 0)
        self.assertEqual(negative["recall"], 0)
        self.assertEqual(negative["specificity"], 1)
        self.assertEqual(negative["roc_auc"], 1)

    def test_validation_uses_requested_best_weights_and_original_sample_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "validation"
            valid.mkdir()
            images = np.zeros((5, 96, 96, 3), dtype=np.uint8)
            labels = np.array([0, 1, 0, 1, 0], dtype=np.uint8).reshape(-1, 1, 1, 1)
            for kind, data in (("x", images), ("y", labels)):
                with h5py.File(valid / f"camelyonpatch_level_2_split_valid_{kind}.h5", "w") as handle:
                    handle.create_dataset(kind, data=data)
            model = BaselineCNN(8)
            for parameter in model.parameters():
                nn.init.zeros_(parameter)
            model.network[-1].bias.data.fill_(-1)
            torch.save({"model_state": model.state_dict(), "epoch": 2}, root / "best.pt")
            model.network[-1].bias.data.fill_(1)
            torch.save({"model_state": model.state_dict(), "epoch": 5}, root / "best_last.pt")
            metrics, actual_labels, logits = evaluate_validation(root / "best.pt", 8, root, "cpu", batch_size=2)
            self.assertEqual(metrics["epoch"], 2)
            np.testing.assert_array_equal(actual_labels, labels.reshape(-1))
            np.testing.assert_array_equal(logits, -np.ones(5))
            self.assertEqual((metrics["tn"], metrics["fn"]), (3, 2))
            self.assertAlmostEqual(metrics["loss"], np.log1p(np.exp(-1)) + 0.4)

    def test_probability_threshold_changes_counts_without_changing_scores(self):
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.2, 0.4, 0.35, 0.8])
        logits = np.log(probabilities / (1 - probabilities))
        baseline = binary_metrics(labels, logits)
        for threshold, counts in ((0.3, (1, 1, 0, 2)), (0.4, (1, 1, 1, 1)), (0.5, (2, 0, 1, 1))):
            with self.subTest(threshold=threshold):
                metrics = binary_metrics(labels, logits, threshold)
                self.assertEqual(tuple(metrics[key] for key in ("tn", "fp", "fn", "tp")), counts)
                self.assertEqual(metrics["threshold"], threshold)
                for key in ("loss", "roc_auc", "pr_auc", "average_precision"):
                    self.assertEqual(metrics[key], baseline[key])

    def test_invalid_probability_thresholds_are_rejected(self):
        for threshold in (0, 1, -0.1, 1.1, float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                binary_metrics(np.array([0, 1]), np.array([-1.0, 1.0]), threshold)


if __name__ == "__main__":
    unittest.main()
