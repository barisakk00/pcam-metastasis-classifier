from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class PCamDataset(Dataset):
    def __init__(self, data_dir, split, augment=False):
        if augment and split != "train":
            raise ValueError("Augmentation is only supported for the training split")
        folder = {"train": "train", "valid": "validation", "test": "test"}[split]
        directory = Path(data_dir) / folder
        self.image_path = directory / f"camelyonpatch_level_2_split_{split}_x.h5"
        label_path = directory / f"camelyonpatch_level_2_split_{split}_y.h5"
        with h5py.File(label_path, "r") as labels:
            self.labels = torch.from_numpy(labels["y"][:].reshape(-1)).float()
        self.augment = augment
        self.image_file = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        if self.image_file is None:
            self.image_file = h5py.File(self.image_path, "r")
        image = torch.from_numpy(self.image_file["x"][index]).permute(2, 0, 1).float() / 255
        if self.augment:
            image = torch.rot90(image, torch.randint(4, ()).item(), dims=(1, 2))
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=(2,))
        return image, self.labels[index]

    def close(self):
        if self.image_file is not None:
            self.image_file.close()
            self.image_file = None
