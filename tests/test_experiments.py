from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcam_classifier.experiments import compare_settings, create_experiments, run_experiments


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

    def test_weight_decay_changes_training_and_is_preserved_on_resume(self):
        configs = [
            {**self.configs[1], "name": "no_decay"},
            {**self.configs[1], "name": "decay", "weight_decay": 0.01},
        ]
        run_experiments(configs, self.data_dir, self.output, "cpu")
        states = [torch.load(self.output / config["name"] / "best_last.pt", weights_only=True) for config in configs]
        self.assertEqual([state["optimizer_state"]["param_groups"][0]["weight_decay"] for state in states], [0.0, 0.01])
        self.assertTrue(any(not torch.equal(states[0]["model_state"][key], states[1]["model_state"][key]) for key in states[0]["model_state"]))
        run_experiments([{**config, "epochs": 2} for config in configs], self.data_dir, self.output, "cpu")
        resumed = torch.load(self.output / "decay" / "best_last.pt", weights_only=True)
        self.assertEqual(resumed["optimizer_state"]["param_groups"][0]["weight_decay"], 0.01)
        self.assertEqual(resumed["epoch"], 2)
        with self.assertRaisesRegex(ValueError, "new experiment name"):
            run_experiments([{**configs[1], "weight_decay": 0.02, "epochs": 2}], self.data_dir, self.output, "cpu")

    def test_generated_names_preserve_values_and_separate_seeds(self):
        rows = create_experiments([0.0001, 0.001], [0.00001, 0.001])
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({row["name"] for row in rows}), 8)
        self.assertEqual(rows[0]["name"], "kanal32-hiz0_0001-ceza0_00001")
        self.assertEqual(rows[1]["name"], "kanal32-hiz0_0001-ceza0_00001-tohum43")
        self.assertEqual(rows[-1]["name"], "kanal32-hiz0_001-ceza0_001-tohum43")
        self.assertEqual(rows[0]["weight_decay"], 0.00001)

    def test_setting_selection_uses_paired_mean_instead_of_best_single_run(self):
        rows = [
            {"base_channels": 32, "learning_rate": rate, "weight_decay": 0.0001,
             "seed": seed, "epochs": 5, "batch_size": 64, "valid_loss": loss, "valid_accuracy": 0.8}
            for rate, seed, loss in ((0.0001, 42, 0.1), (0.0001, 43, 0.7), (0.001, 42, 0.3), (0.001, 43, 0.3))
        ]
        fixed = {"base_channels": 32, "weight_decay": 0.0001}
        ranked = compare_settings(rows, "learning_rate", fixed)
        self.assertEqual(ranked[0]["learning_rate"], 0.001)
        self.assertAlmostEqual(ranked[0]["mean_valid_loss"], 0.3)
        self.assertEqual(ranked[0]["std_valid_loss"], 0)
        with self.assertRaisesRegex(ValueError, "requested seeds"):
            compare_settings(rows[:-1], "learning_rate", fixed)
        with self.assertRaisesRegex(ValueError, "epoch and batch budgets"):
            compare_settings([{**row, "epochs": 6 if index == 0 else 5} for index, row in enumerate(rows)], "learning_rate", fixed)


if __name__ == "__main__":
    unittest.main()
