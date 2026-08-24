"""
UCF CC50 Crowd Dataset Preparation

The UCF CC50 dataset contains:
- 50 images of crowds with varying densities (94 to 4543 people per image)
- Ground truth: dot annotations (x, y coordinates) marking each person's head

Annotation format: Each .txt file contains one line per person with format:
    <x_coordinate> <y_coordinate>

This script:
1. Downloads the dataset (if not present)
2. Inspects annotation format
3. Generates density maps from dot annotations using Gaussian kernels
4. Splits into train/val sets
"""

import os
import sys
import yaml
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def load_config():
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def inspect_dataset(config):
    """Inspect the UCF CC50 dataset structure and annotation format."""
    image_dir = Path(config["dataset"]["image_dir"])
    ann_dir = Path(config["dataset"]["annotation_dir"])

    print("=" * 60)
    print("UCF CC50 Dataset Inspection")
    print("=" * 60)

    if not image_dir.exists():
        print(f"\nImage directory not found: {image_dir}")
        print("Please download the UCF CC50 dataset from:")
        print("  https://www.crcv.ucf.edu/data/crowd.php")
        print("\nExpected structure:")
        print(f"  {image_dir}/")
        print("    ├── img_0001.jpg")
        print("    ├── img_0002.jpg")
        print("    └── ...")
        return False

    images = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")))

    if len(images) == 0:
        print(f"\nNo images found in {image_dir}")
        return False

    print(f"\nFound {len(images)} images")

    if not ann_dir.exists():
        print(f"Annotation directory not found: {ann_dir}")
        return False

    annotations = sorted(list(ann_dir.glob("*.txt")))
    print(f"Found {len(annotations)} annotation files")

    # Inspect first few annotations
    print("\n--- Annotation Format Inspection ---")
    for ann_file in annotations[:3]:
        with open(ann_file, "r") as f:
            lines = f.readlines()
        count = len([l for l in lines if l.strip()])
        print(f"\n{ann_file.name}: {count} people")
        print(f"  First 5 lines:")
        for line in lines[:5]:
            print(f"    {line.strip()}")

    # Count people per image
    counts = []
    for ann_file in annotations:
        with open(ann_file, "r") as f:
            lines = [l for l in f.readlines() if l.strip()]
        counts.append(len(lines))

    counts = np.array(counts)
    print(f"\n--- Dataset Statistics ---")
    print(f"  People per image:")
    print(f"    Min: {counts.min()}")
    print(f"    Max: {counts.max()}")
    print(f"    Mean: {counts.mean():.1f}")
    print(f"    Median: {np.median(counts):.1f}")
    print(f"    Total people: {counts.sum()}")

    return True


def generate_density_map(image_shape, points, sigma=15):
    """
    Generate a density map from ground truth point annotations.

    Uses geometry-adaptive Gaussian kernel: for each person annotation,
    a Gaussian is placed centered at that point, with sigma proportional
    to the average distance to k-nearest neighbors.

    Args:
        image_shape: (height, width) of the output density map
        points: list of (x, y) coordinates of person annotations
        sigma: default Gaussian sigma (used as fallback)

    Returns:
        density_map: numpy array of shape (height, width)
    """
    density_map = np.zeros(image_shape, dtype=np.float64)
    num_points = len(points)

    if num_points == 0:
        return density_map

    k = 3  # number of nearest neighbors for adaptive sigma

    for i, (x, y) in enumerate(points):
        # Find k nearest neighbors
        if num_points > 1:
            distances = []
            for j, (xj, yj) in enumerate(points):
                if i != j:
                    dist = np.sqrt((x - xj) ** 2 + (y - yj) ** 2)
                    distances.append(dist)
            distances.sort()
            k_nn = min(k, len(distances))
            sigma_i = max(distances[k_nn - 1] / 2.0, sigma) if k_nn > 0 else sigma
        else:
            sigma_i = sigma

        # Ensure coordinates are within bounds
        xi = max(0, min(int(round(x)), image_shape[1] - 1))
        yi = max(0, min(int(round(y)), image_shape[0] - 1))

        # Add Gaussian
        x_range = np.arange(image_shape[1])
        y_range = np.arange(image_shape[0])
        xx, yy = np.meshgrid(x_range, y_range)
        gaussian = np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / (2 * sigma_i ** 2))
        density_map += gaussian

    return density_map


def prepare_dataset(config):
    """Prepare dataset: generate density maps and create train/val splits."""
    image_dir = Path(config["dataset"]["image_dir"])
    ann_dir = Path(config["dataset"]["annotation_dir"])
    root_dir = Path(config["dataset"]["root_dir"])

    images = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")))
    annotations = sorted(ann_dir.glob("*.txt"))

    print(f"\nPreparing {len(images)} images with density maps...")

    # Create density map output directory
    density_dir = root_dir / "density_maps"
    density_dir.mkdir(exist_ok=True)

    # Also create a version with resized images for training
    processed_img_dir = root_dir / "processed_images"
    processed_img_dir.mkdir(exist_ok=True)

    target_size = tuple(config["dataset"]["image_size"])  # (224, 224)

    dataset_info = []

    for i, (img_path, ann_path) in enumerate(zip(images, annotations)):
        # Load image
        img = Image.open(img_path)
        orig_w, orig_h = img.size

        # Load annotations
        points = []
        with open(ann_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 2:
                        x, y = float(parts[0]), float(parts[1])
                        points.append((x, y))

        # Generate full-resolution density map
        density_full = generate_density_map((orig_h, orig_w), points)

        # Resize density map to target size
        density_resized = np.array(
            Image.fromarray(density_full).resize(target_size, Image.BILINEAR)
        )
        # Scale density by area ratio to preserve count
        scale_factor = (orig_w * orig_h) / (target_size[0] * target_size[1])
        density_resized *= scale_factor

        # Resize image
        img_resized = img.resize(target_size, Image.BILINEAR)

        # Save
        base_name = img_path.stem
        img_resized.save(processed_img_dir / f"{base_name}.jpg")
        np.save(density_dir / f"{base_name}.npy", density_resized.astype(np.float32))

        count = len(points)
        dataset_info.append({
            "filename": base_name,
            "original_size": [orig_w, orig_h],
            "count": count,
            "max_density": float(density_resized.max()),
            "mean_density": float(density_resized.mean()),
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(images)}: {base_name} ({count} people)")

    # Save dataset info
    info_path = root_dir / "dataset_info.json"
    with open(info_path, "w") as f:
        json.dump(dataset_info, f, indent=2)

    # Create train/val split
    np.random.seed(42)
    indices = np.random.permutation(len(images))
    split = int(len(images) * config["dataset"]["train_split"])
    train_indices = indices[:split]
    val_indices = indices[split:]

    splits = {
        "train": [dataset_info[i]["filename"] for i in train_indices],
        "val": [dataset_info[i]["filename"] for i in val_indices],
    }

    split_path = root_dir / "splits.json"
    with open(split_path, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"\n--- Dataset Preparation Complete ---")
    print(f"  Total images: {len(images)}")
    print(f"  Train: {len(splits['train'])}")
    print(f"  Val: {len(splits['val'])}")
    print(f"  Processed images: {processed_img_dir}")
    print(f"  Density maps: {density_dir}")
    print(f"  Dataset info: {info_path}")
    print(f"  Splits: {split_path}")

    return dataset_info, splits


def generate_sample_data(config):
    """
    Generate synthetic sample data for testing when UCF dataset is not available.
    Creates random crowd images with dot annotations.
    """
    print("\n--- Generating Synthetic Sample Data ---")
    print("NOTE: This is for testing only. Use real UCF CC50 for actual training.")

    root_dir = Path(config["dataset"]["root_dir"])
    image_dir = Path(config["dataset"]["image_dir"])
    ann_dir = Path(config["dataset"]["annotation_dir"])

    image_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    num_samples = 50
    target_size = tuple(config["dataset"]["image_size"])

    dataset_info = []

    for i in range(num_samples):
        # Random crowd count (10 to 300 people)
        count = np.random.randint(10, 300)

        # Generate random points
        points = []
        for _ in range(count):
            x = np.random.randint(10, target_size[0] - 10)
            y = np.random.randint(10, target_size[1] - 10)
            points.append((x, y))

        # Create synthetic crowd image (gray background with colored dots)
        img = np.random.randint(30, 80, (target_size[1], target_size[0], 3), dtype=np.uint8)
        for x, y in points:
            # Draw a small circle for each person
            cv2_color = (100 + np.random.randint(0, 50), 150 + np.random.randint(0, 50), 200 + np.random.randint(0, 55))
            cv2.circle(img, (int(x), int(y)), radius=3, color=cv2_color, thickness=-1)

        # Save image
        img_name = f"synth_{i:04d}.jpg"
        Image.fromarray(img).save(image_dir / img_name)

        # Save annotations
        ann_name = f"synth_{i:04d}.txt"
        with open(ann_dir / ann_name, "w") as f:
            for x, y in points:
                f.write(f"{x} {y}\n")

        dataset_info.append({
            "filename": f"synth_{i:04d}",
            "original_size": list(target_size),
            "count": count,
            "max_density": 0.0,
            "mean_density": 0.0,
        })

    print(f"Generated {num_samples} synthetic samples in {image_dir}")
    return dataset_info


if __name__ == "__main__":
    config = load_config()

    # First try to inspect real dataset
    has_real_data = inspect_dataset(config)

    if has_real_data:
        prepare_dataset(config)
    else:
        print("\n" + "=" * 60)
        print("UCF CC50 dataset not found locally.")
        print("Generating synthetic data for pipeline testing...")
        print("=" * 60)
        generate_sample_data(config)
        prepare_dataset(config)
