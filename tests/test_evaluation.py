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


if __name__ == "__main__":
    unittest.main()
