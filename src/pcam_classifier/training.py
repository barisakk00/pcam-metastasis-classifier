from pathlib import Path
import json
import warnings

import torch
from tqdm import tqdm


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc="Train" if training else "Validation", mininterval=10):
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += ((logits >= 0) == labels.bool()).sum().item()
            total += labels.size(0)
    return {"loss": total_loss / total, "accuracy": correct / total}


def load_checkpoint(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    last_path = checkpoint_path.with_name(checkpoint_path.stem + "_last.pt")
    states = [
        torch.load(path, map_location="cpu", weights_only=True)
        for path in (last_path, checkpoint_path) if path.exists()
    ]
    return max(states, key=lambda state: state["epoch"], default=None)


def load_history(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    saved = load_checkpoint(checkpoint_path)
    if saved is not None and "history" in saved:
        return saved["history"]
    history_path = checkpoint_path.with_name(checkpoint_path.stem + "_history.json")
    if history_path.exists():
        return json.loads(history_path.read_text(encoding="utf-8"))
    return []


def save_checkpoint(state, path):
    partial = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, partial)
    partial.replace(path)


def train_model(model, train_loader, valid_loader, criterion, optimizer, device, epochs, checkpoint_path):
    device = torch.device(device)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = checkpoint_path.with_name(checkpoint_path.stem + "_last.pt")
    history_path = checkpoint_path.with_name(checkpoint_path.stem + "_history.json")
    settings = {
        "batch_size": train_loader.batch_size,
        "train_size": len(train_loader.dataset), "valid_size": len(valid_loader.dataset),
        "optimizer": type(optimizer).__name__,
        "learning_rates": [group["lr"] for group in optimizer.param_groups],
        "loader_generators": [loader.generator is not None for loader in (train_loader, valid_loader)],
    }
    history = []
    best_loss = float("inf")
    start_epoch = 0
    optimizer_restarted_after_epoch = None
    saved = load_checkpoint(checkpoint_path)
    if saved is not None:
        if "settings" in saved and saved["settings"] != settings:
            raise ValueError("Training settings changed; use a different checkpoint_path for a new run")
        model.load_state_dict(saved["model_state"])
        start_epoch = saved["epoch"]
        best_loss = saved.get("best_valid_loss", saved["valid_loss"])
        history = saved["history"] if "history" in saved else load_history(checkpoint_path)
        optimizer_restarted_after_epoch = saved.get("optimizer_restarted_after_epoch")
        if "optimizer_state" in saved:
            optimizer.load_state_dict(saved["optimizer_state"])
            torch.set_rng_state(saved["torch_rng_state"])
            if device.type == "cuda" and saved["cuda_rng_states"] is not None:
                torch.cuda.set_rng_state_all(saved["cuda_rng_states"])
            for loader, rng_state in zip((train_loader, valid_loader), saved["loader_rng_states"]):
                if rng_state is not None:
                    loader.generator.set_state(rng_state)
        else:
            optimizer.state.clear()
            optimizer_restarted_after_epoch = start_epoch
            warnings.warn("Legacy checkpoint has weights only; continuing with a new optimizer", stacklevel=2)
    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        train = run_epoch(model, train_loader, criterion, device, optimizer)
        valid = run_epoch(model, valid_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train["loss"], "train_accuracy": train["accuracy"],
            "valid_loss": valid["loss"], "valid_accuracy": valid["accuracy"],
        })
        tqdm.write(f"Epoch {epoch}: train loss {train['loss']:.4f}, valid loss {valid['loss']:.4f}, valid accuracy {valid['accuracy']:.4f}")
        improved = valid["loss"] < best_loss
        if improved:
            best_loss = valid["loss"]
        state = {
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "epoch": epoch, "valid_loss": valid["loss"], "best_valid_loss": best_loss,
            "history": history, "settings": settings,
            "optimizer_restarted_after_epoch": optimizer_restarted_after_epoch,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "loader_rng_states": [
                loader.generator.get_state() if loader.generator is not None else None
                for loader in (train_loader, valid_loader)
            ],
        }
        if improved:
            save_checkpoint(state, checkpoint_path)
        save_checkpoint(state, last_path)
        partial = history_path.with_suffix(".json.tmp")
        partial.write_text(json.dumps(history, indent=2), encoding="utf-8")
        partial.replace(history_path)
    return history
