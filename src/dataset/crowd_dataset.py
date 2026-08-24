"""
PyTorch Dataset for Crowd Density Estimation.

Loads processed images and their corresponding density maps
for training and validation of the crowd density model.
"""

import json
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class CrowdDataset(Dataset):
    """Dataset for crowd density estimation."""

    def __init__(self, root_dir, filenames, transform=None, density_transform=None):
        """
        Args:
            root_dir: Root directory containing processed_images/ and density_maps/
            filenames: List of filenames (without extension) to include
            transform: Optional transform for input images
            density_transform: Optional transform for density maps
        """
        self.root_dir = Path(root_dir)
        self.img_dir = self.root_dir / "processed_images"
        self.density_dir = self.root_dir / "density_maps"
        self.filenames = filenames
        self.transform = transform
        self.density_transform = density_transform

        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        # Load image
        img_path = self.img_dir / f"{filename}.jpg"
        if not img_path.exists():
            img_path = self.img_dir / f"{filename}.png"
        image = Image.open(img_path).convert("RGB")

        # Load density map
        density_path = self.density_dir / f"{filename}.npy"
        density = np.load(str(density_path)).astype(np.float32)

        # Apply transforms
        image = self.transform(image)

        # Convert density map to tensor
        density = torch.from_numpy(density).unsqueeze(0)  # (1, H, W)

        # Compute count
        count = density.sum().item()

        return image, density, count


def create_dataloaders(config, mode="train"):
    """Create train and validation dataloaders."""
    root_dir = Path(config["dataset"]["root_dir"])
    splits_path = root_dir / "splits.json"

    with open(splits_path, "r") as f:
        splits = json.load(f)

    train_dataset = CrowdDataset(
        root_dir=root_dir,
        filenames=splits["train"],
    )

    val_dataset = CrowdDataset(
        root_dir=root_dir,
        filenames=splits["val"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )

    return train_loader, val_loader
