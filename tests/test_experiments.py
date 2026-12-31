from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcam_classifier.experiments import run_experiments


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "data"
        for split, folder, count in (("train", "train", 6), ("valid", "validation", 4)):
            directory = self.data_dir / folder
            directory.mkdir(parents=True)
            images = np.random.default_rng(42).integers(0, 256, (count, 96, 96, 3), dtype=np.uint8)
            labels = (np.arange(count) % 2).reshape(-1, 1, 1, 1).astype(np.uint8)
            for kind, data in (("x", images), ("y", labels)):
                with h5py.File(directory / f"camelyonpatch_level_2_split_{split}_{kind}.h5", "w") as handle:
                    handle.create_dataset(kind, data=data)
        self.configs = [
            {"name": "wide", "base_channels": 16, "learning_rate": 0.001, "batch_size": 4, "seed": 42, "epochs": 1},
            {"name": "small", "base_channels": 8, "learning_rate": 0.001, "batch_size": 4, "seed": 42, "epochs": 1},
        ]
        self.output = self.root / "experiments"

    def tearDown(self):
        self.temporary.cleanup()

    def test_independent_trials_are_ranked_and_completed_trials_are_reused(self):
        first = run_experiments(self.configs, self.data_dir, self.output, "cpu")
        self.assertEqual([row["valid_loss"] for row in first], sorted(row["valid_loss"] for row in first))
        self.assertEqual(len({row["checkpoint"] for row in first}), 2)
        sizes = {row["base_channels"]: row["parameters"] for row in first}
        self.assertGreater(sizes[16], sizes[8])
        snapshots = {p: p.read_bytes() for p in self.output.rglob("*.pt")}
        again = run_experiments(self.configs, self.data_dir, self.output, "cpu")
        self.assertEqual(first, again)
        self.assertTrue(all(p.read_bytes() == data for p, data in snapshots.items()))

    def test_increasing_equal_budget_continues_each_trial(self):
        run_experiments(self.configs, self.data_dir, self.output, "cpu")
        configs = [{**config, "epochs": 2} for config in self.configs]
        run_experiments(configs, self.data_dir, self.output, "cpu")
        for config in configs:
            state = torch.load(self.output / config["name"] / "best_last.pt", weights_only=True)
            self.assertEqual(state["epoch"], 2)
            self.assertEqual([row["epoch"] for row in state["history"]], [1, 2])

    def test_changed_parameters_and_unequal_budgets_are_rejected(self):
        run_experiments(self.configs, self.data_dir, self.output, "cpu")
        changed = [{**self.configs[0], "learning_rate": 0.01}, self.configs[1]]
        with self.assertRaisesRegex(ValueError, "new experiment name"):
            run_experiments(changed, self.data_dir, self.output, "cpu")
        unequal = [self.configs[0], {**self.configs[1], "epochs": 2}]
        with self.assertRaisesRegex(ValueError, "same positive epoch budget"):
            run_experiments(unequal, self.data_dir, self.output, "cpu")


if __name__ == "__main__":
    unittest.main()
