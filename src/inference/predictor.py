"""
Fast inference module for crowd density estimation.

Optimized for CPU speed:
- Direct numpy-to-tensor (no PIL conversion)
- torch.no_grad() for inference
- Pre-allocated buffers
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from torchvision import transforms

from src.model.csrnet import CSRNet


class CrowdDensityPredictor:
    """Fast wrapper for crowd density prediction."""

    def __init__(self, model_path, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Load model
        self.model = CSRNet(pretrained_backbone=False)
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(device)
        self.model.eval()

        # ImageNet normalization values
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def predict_from_frame(self, frame):
        """
        Predict density from an OpenCV frame (BGR).
        Optimized: no PIL, direct numpy -> tensor.

        Args:
            frame: numpy array (H, W, 3) in BGR format, already resized

        Returns:
            density_map: numpy array (H, W)
            count: estimated crowd count
        """
        h, w = frame.shape[:2]

        # BGR -> RGB -> float -> normalize -> CHW -> tensor
        rgb = frame[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            density = self.model(tensor)

        density_map = density.squeeze().cpu().numpy()
        count = density_map.sum()

        return density_map, float(count)

    def generate_heatmap_overlay(self, frame, density_map, alpha=0.4,
                                  colormap=cv2.COLORMAP_JET):
        """Generate heatmap overlay on video frame."""
        dmin = density_map.min()
        dmax = density_map.max()
        if dmax > dmin:
            density_norm = ((density_map - dmin) / (dmax - dmin) * 255).astype(np.uint8)
        else:
            density_norm = np.zeros_like(density_map, dtype=np.uint8)

        heatmap = cv2.applyColorMap(density_norm, colormap)

        if heatmap.shape[:2] != frame.shape[:2]:
            heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))

        return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
