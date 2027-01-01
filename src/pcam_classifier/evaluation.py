import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PCamDataset
from .model import BaselineCNN


def binary_metrics(labels, logits, threshold=0.5):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    predictions = logits >= np.log(threshold / (1 - threshold))
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(labels, logits)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.as_tensor(logits, dtype=torch.float64),
        torch.as_tensor(labels, dtype=torch.float64),
    ).item()
    return {
        "loss": loss, "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, logits)),
        "pr_auc": float(auc(recall, precision)),
        "average_precision": float(average_precision_score(labels, logits)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": threshold,
    }


def evaluate_validation(checkpoint_path, base_channels, data_dir, device, batch_size=64):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = BaselineCNN(base_channels).to(device)
    model.load_state_dict(saved["model_state"])
    model.eval()
    dataset = PCamDataset(data_dir, "valid")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    scores = []
    try:
        with torch.inference_mode():
            for images, _ in tqdm(loader, desc="Validation metrics", mininterval=10):
                scores.append(model(images.to(device)).cpu().numpy())
    finally:
        dataset.close()
    logits = np.concatenate(scores)
    labels = dataset.labels.numpy().astype(np.int64)
    metrics = {"epoch": saved["epoch"], **binary_metrics(labels, logits)}
    return metrics, labels, logits
