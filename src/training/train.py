"""
Training module for Crowd Density Estimation Model.

Trains CSRNet on UCF CC50 dataset using:
- MSE loss between predicted and ground truth density maps
- Adam optimizer with cosine annealing LR schedule
- Early stopping based on validation MAE
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import yaml
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.dataset.crowd_dataset import create_dataloaders
from src.model.csrnet import CSRNet, load_model


class CrowdDensityLoss(nn.Module):
    """Combined MSE + MAE loss for density map estimation."""

    def __init__(self, mse_weight=1.0, mae_weight=0.0):
        super(CrowdDensityLoss, self).__init__()
        self.mse_weight = mse_weight
        self.mae_weight = mae_weight

    def forward(self, pred, target):
        mse_loss = nn.functional.mse_loss(pred, target)
        mae_loss = nn.functional.l1_loss(pred, target)
        return self.mse_weight * mse_loss + self.mae_weight * mae_loss


def compute_metrics(pred_density, gt_density):
    """Compute MAE and RMSE for crowd count prediction."""
    pred_count = pred_density.sum(dim=(1, 2, 3)).detach().cpu().numpy()
    gt_count = gt_density.sum(dim=(1, 2, 3)).detach().cpu().numpy()

    mae = np.mean(np.abs(pred_count - gt_count))
    rmse = np.sqrt(np.mean((pred_count - gt_count) ** 2))

    return mae, rmse, pred_count, gt_count


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_mae = 0
    num_batches = 0

    pbar = tqdm(train_loader, desc="Training")
    for images, densities, counts in pbar:
        images = images.to(device)
        densities = densities.to(device)

        optimizer.zero_grad()
        pred_densities = model(images)
        loss = criterion(pred_densities, densities)
        loss.backward()
        optimizer.step()

        mae, rmse, _, _ = compute_metrics(pred_densities, densities)
        total_loss += loss.item()
        total_mae += mae
        num_batches += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "mae": f"{mae:.2f}",
        })

    avg_loss = total_loss / num_batches
    avg_mae = total_mae / num_batches
    return avg_loss, avg_mae


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    total_mae = 0
    total_rmse = 0
    num_batches = 0

    all_pred_counts = []
    all_gt_counts = []

    with torch.no_grad():
        for images, densities, counts in tqdm(val_loader, desc="Validating"):
            images = images.to(device)
            densities = densities.to(device)

            pred_densities = model(images)
            loss = criterion(pred_densities, densities)

            mae, rmse, pred_counts, gt_counts = compute_metrics(pred_densities, densities)

            total_loss += loss.item()
            total_mae += mae
            total_rmse += rmse
            num_batches += 1

            all_pred_counts.extend(pred_counts.tolist())
            all_gt_counts.extend(gt_counts.tolist())

    avg_loss = total_loss / max(num_batches, 1)
    avg_mae = total_mae / max(num_batches, 1)
    avg_rmse = total_rmse / max(num_batches, 1)

    return avg_loss, avg_mae, avg_rmse, all_pred_counts, all_gt_counts


def train(config_path="config.yaml"):
    """Main training loop."""
    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() and config["training"]["use_gpu"] else "cpu")
    print(f"Using device: {device}")

    # Create dataloaders
    print("Loading dataset...")
    train_loader, val_loader = create_dataloaders(config)
    print(f"Train: {len(train_loader.dataset)} samples")
    print(f"Val: {len(val_loader.dataset)} samples")

    # Model
    model = load_model(config, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Loss, optimizer, scheduler
    criterion = CrowdDensityLoss(mse_weight=1.0, mae_weight=0.0)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["epochs"],
        eta_min=1e-7,
    )

    # Training history
    history = {
        "train_loss": [],
        "train_mae": [],
        "val_loss": [],
        "val_mae": [],
        "val_rmse": [],
        "learning_rate": [],
    }

    best_val_mae = float("inf")
    patience_counter = 0
    patience = config["training"]["early_stopping_patience"]

    # Checkpoint directory
    checkpoint_dir = Path(config["model"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)

    for epoch in range(config["training"]["epochs"]):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch + 1}/{config['training']['epochs']} (lr={current_lr:.6f})")

        # Train
        train_loss, train_mae = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Validate
        val_loss, val_mae, val_rmse, pred_counts, gt_counts = validate(
            model, val_loader, criterion, device
        )

        # Update scheduler
        scheduler.step()

        # Record history
        history["train_loss"].append(train_loss)
        history["train_mae"].append(train_mae)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_mae)
        history["val_rmse"].append(val_rmse)
        history["learning_rate"].append(current_lr)

        print(f"  Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.2f}")
        print(f"  Val Loss:   {val_loss:.4f}, Val MAE: {val_mae:.2f}, Val RMSE: {val_rmse:.2f}")

        # Save best model
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "config": config,
            }, config["model"]["best_model_path"])
            print(f"  -> Saved best model (MAE: {val_mae:.2f})")
        else:
            patience_counter += 1
            print(f"  No improvement for {patience_counter}/{patience} epochs")

        # Save periodic checkpoint
        if (epoch + 1) % config["training"]["save_every"] == 0:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "history": history,
            }, checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pth")

        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

    # Save history
    history_path = checkpoint_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print("Training Complete")
    print(f"Best Validation MAE: {best_val_mae:.2f}")
    print(f"Model saved to: {config['model']['best_model_path']}")
    print(f"History saved to: {history_path}")
    print("=" * 60)

    return history


if __name__ == "__main__":
    train()
