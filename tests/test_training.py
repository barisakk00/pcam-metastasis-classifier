from pathlib import Path
import json
import sys
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcam_classifier.training import load_history, train_model


class TrainingCheckpointTests(unittest.TestCase):
    def make_run(self):
        torch.manual_seed(12)
        model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Dropout(0.2), nn.Linear(8, 1), nn.Flatten(0))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        images = torch.arange(30).reshape(10, 3).float() / 30
        labels = (torch.arange(10) % 2).float()
        train = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(19))
        valid = DataLoader(TensorDataset(images[:6], labels[:6]), batch_size=4)
        return model, optimizer, train, valid

    def fit(self, run, path, epochs):
        model, optimizer, train, valid = run
        return train_model(model, train, valid, nn.BCEWithLogitsLoss(), optimizer, "cpu", epochs, path)

    def test_resumed_run_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            continuous = self.make_run()
            expected = self.fit(continuous, root / "continuous.pt", 3)
            self.fit(self.make_run(), root / "split.pt", 1)
            resumed = self.make_run()
            actual = self.fit(resumed, root / "split.pt", 2)
            self.assertEqual(actual, expected)
            for left, right in zip(continuous[0].parameters(), resumed[0].parameters()):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            saved = torch.load(root / "split_last.pt", weights_only=True)
            self.assertEqual(saved["epoch"], 3)
            self.assertEqual(load_history(root / "split.pt"), actual)
            self.assertEqual(json.loads((root / "split_history.json").read_text()), actual)
            self.assertTrue(all(int(state["step"]) == 9 for state in saved["optimizer_state"]["state"].values()))

    def test_worse_epoch_preserves_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            self.fit(self.make_run(), path, 1)
            last_path = path.with_name("model_last.pt")
            for state_path in (path, last_path):
                state = torch.load(state_path, weights_only=True)
                state["best_valid_loss"] = 0.0
                torch.save(state, state_path)
            best_bytes = path.read_bytes()
            self.fit(self.make_run(), path, 1)
            self.assertEqual(path.read_bytes(), best_bytes)
            saved = torch.load(last_path, weights_only=True)
            self.assertEqual(saved["epoch"], 2)
            self.assertEqual(saved["best_valid_loss"], 0.0)
            self.assertEqual([row["epoch"] for row in saved["history"]], [1, 2])

    def test_legacy_checkpoint_keeps_history_and_reports_optimizer_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            history = self.fit(self.make_run(), path, 1)
            full = torch.load(path, weights_only=True)
            legacy = {key: full[key] for key in ("model_state", "epoch", "valid_loss")}
            torch.save(legacy, path)
            path.with_name("model_last.pt").unlink()
            with self.assertWarnsRegex(UserWarning, "new optimizer"):
                continued = self.fit(self.make_run(), path, 1)
            self.assertEqual(continued[0], history[0])
            self.assertEqual([row["epoch"] for row in continued], [1, 2])
            saved = torch.load(path.with_name("model_last.pt"), weights_only=True)
            self.assertEqual(saved["optimizer_restarted_after_epoch"], 1)
            self.assertTrue(saved["optimizer_state"]["state"])

    def test_changed_learning_rate_requires_a_new_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            self.fit(self.make_run(), path, 1)
            run = self.make_run()
            run[1].param_groups[0]["lr"] = 0.1
            with self.assertRaisesRegex(ValueError, "settings changed"):
                self.fit(run, path, 1)

    def test_newer_completed_best_checkpoint_survives_interrupted_last_save(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "model.pt"
            self.fit(self.make_run(), path, 1)
            last_path = root / "model_last.pt"
            first_state = last_path.read_bytes()
            self.fit(self.make_run(), path, 2)
            path.write_bytes(last_path.read_bytes())
            last_path.write_bytes(first_state)
            self.assertEqual([row["epoch"] for row in load_history(path)], [1, 2, 3])
            resumed = self.make_run()
            actual = self.fit(resumed, path, 1)
            continuous = self.make_run()
            expected = self.fit(continuous, root / "continuous.pt", 4)
            self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
