from pathlib import Path
import json
from statistics import mean, stdev

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PCamDataset
from .model import BaselineCNN
from .training import load_checkpoint, train_model


def create_experiments(learning_rates, weight_decays, seeds=(42, 43), base_channels=32):
    experiments = []
    for learning_rate in learning_rates:
        rate_name = f"{learning_rate:.8f}".rstrip("0").rstrip(".").replace(".", "_")
        for weight_decay in weight_decays:
            decay_name = f"{weight_decay:.8f}".rstrip("0").rstrip(".").replace(".", "_")
            for seed in seeds:
                name = f"kanal{base_channels}-hiz{rate_name}-ceza{decay_name}"
                if seed != 42:
                    name += f"-tohum{seed}"
                experiments.append({
                    "name": name, "base_channels": base_channels,
                    "learning_rate": learning_rate, "weight_decay": weight_decay, "seed": seed,
                })
    return experiments


def compare_settings(results, parameter, fixed, seeds=(42, 43)):
    groups = {}
    for row in results:
        if all(row.get(key, 0.0) == value for key, value in fixed.items()):
            groups.setdefault(row.get(parameter, 0.0), []).append(row)
    budgets = {(row["epochs"], row["batch_size"]) for runs in groups.values() for row in runs}
    if len(budgets) != 1:
        raise ValueError("Compare settings using the same epoch and batch budgets")
    comparison = []
    for value, runs in groups.items():
        if sorted(row["seed"] for row in runs) != sorted(seeds):
            raise ValueError("Each setting must contain exactly the requested seeds")
        losses = [row["valid_loss"] for row in runs]
        comparison.append({
            **fixed, parameter: value, "seeds": sorted(seeds),
            "mean_valid_loss": mean(losses), "std_valid_loss": stdev(losses),
            "mean_valid_accuracy": mean(row["valid_accuracy"] for row in runs),
        })
    return sorted(comparison, key=lambda row: (row["mean_valid_loss"], row[parameter]))


def run_experiments(configs, data_dir, output_dir, device):
    budgets = {config["epochs"] for config in configs}
    if len(budgets) != 1 or min(budgets) < 1:
        raise ValueError("Compare experiments using the same positive epoch budget")
    results = []
    output_dir = Path(output_dir)
    for config in configs:
        directory = output_dir / config["name"]
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / "config.json"
        parameters = {key: value for key, value in config.items() if key != "epochs"}
        if config_path.exists() and json.loads(config_path.read_text()) != parameters:
            raise ValueError("Experiment parameters changed; choose a new experiment name")
        config_path.write_text(json.dumps(parameters, indent=2), encoding="utf-8")
        checkpoint_path = directory / "best.pt"
        saved = load_checkpoint(checkpoint_path)
        completed = saved["epoch"] if saved is not None else 0
        if completed > config["epochs"]:
            raise ValueError("An experiment already exceeds the requested epoch budget")
        torch.manual_seed(config["seed"])
        model = BaselineCNN(config["base_channels"]).to(device)
        if completed < config["epochs"]:
            train = PCamDataset(data_dir, "train", augment=True)
            valid = PCamDataset(data_dir, "valid")
            try:
                train_loader = DataLoader(
                    train, batch_size=config["batch_size"], shuffle=True, num_workers=0,
                    generator=torch.Generator().manual_seed(config["seed"]),
                )
                valid_loader = DataLoader(valid, batch_size=config["batch_size"], shuffle=False, num_workers=0)
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=config["learning_rate"],
                    weight_decay=config.get("weight_decay", 0.0),
                )
                tqdm.write(f"{config['name']}: kayıtlı {completed}, hedef {config['epochs']}; {config['epochs'] - completed} ek epoch eğitilecek.")
                train_model(
                    model, train_loader, valid_loader, nn.BCEWithLogitsLoss(), optimizer,
                    device, config["epochs"] - completed, checkpoint_path,
                )
            finally:
                train.close()
                valid.close()
        else:
            tqdm.write(f"{config['name']}: {completed}/{config['epochs']} epoch tamamlandı; eğitim atlandı, kayıtlı sonuçlar kullanılıyor.")
        best = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        results.append({
            **config, "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best["epoch"], "valid_loss": best["valid_loss"],
            "valid_accuracy": best["history"][best["epoch"] - 1]["valid_accuracy"],
            "checkpoint": str(checkpoint_path.relative_to(output_dir)),
        })
    results.sort(key=lambda row: row["valid_loss"])
    partial = output_dir / "comparison.json.tmp"
    partial.write_text(json.dumps(results, indent=2), encoding="utf-8")
    partial.replace(output_dir / "comparison.json")
    return results
