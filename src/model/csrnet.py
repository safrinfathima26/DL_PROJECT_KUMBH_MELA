"""
CSRNet: Convolutional Neural Networks for Crowd Counting and Density Estimation.

Architecture:
- Front-end: VGG-16 (pretrained on ImageNet) for feature extraction
- Back-end: Dilated convolutional layers for density map estimation

Reference: Li et al., "CSRNet: Dilated Convolutional Neural Networks for
Understanding the Highly Congested Scenes", CVPR 2018.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CSRNet(nn.Module):
    """
    CSRNet for crowd density estimation.

    Takes an RGB image and outputs a density map of the same spatial resolution.
    The estimated crowd count is the sum of all values in the density map.
    """

    def __init__(self, pretrained_backbone=True):
        super(CSRNet, self).__init__()

        # Front-end: VGG-16 feature extractor (layers up to conv5_3)
        vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained_backbone else None)

        # Extract feature layers (up to pool5)
        self.frontend = nn.Sequential(
            # Block 1
            vgg16.features[0],   # conv1_1
            vgg16.features[1],   # relu1_1
            vgg16.features[2],   # conv1_2
            vgg16.features[3],   # relu1_2
            vgg16.features[4],   # pool1

            # Block 2
            vgg16.features[5],   # conv2_1
            vgg16.features[6],   # relu2_1
            vgg16.features[7],   # conv2_2
            vgg16.features[8],   # relu2_2
            vgg16.features[9],   # pool2

            # Block 3
            vgg16.features[10],  # conv3_1
            vgg16.features[11],  # relu3_1
            vgg16.features[12],  # conv3_2
            vgg16.features[13],  # relu3_2
            vgg16.features[14],  # conv3_3
            vgg16.features[15],  # relu3_3
            vgg16.features[16],  # pool3

            # Block 4
            vgg16.features[17],  # conv4_1
            vgg16.features[18],  # relu4_1
            vgg16.features[19],  # conv4_2
            vgg16.features[20],  # relu4_2
            vgg16.features[21],  # conv4_3
            vgg16.features[22],  # relu4_3
            vgg16.features[23],  # pool4

            # Block 5
            vgg16.features[24],  # conv5_1
            vgg16.features[25],  # relu5_1
            vgg16.features[26],  # conv5_2
            vgg16.features[27],  # relu5_2
            vgg16.features[28],  # conv5_3
            vgg16.features[29],  # relu5_3
        )

        # Back-end: dilated convolutional layers
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),  # Output single-channel density map
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize backend weights with Kaiming initialization."""
        for m in self.backend.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, 3, H, W)

        Returns:
            density_map: Predicted density map of shape (B, 1, H, W)
        """
        frontend_features = self.frontend(x)
        density_map = self.backend(frontend_features)
        # Upsample to match input spatial dimensions
        density_map = torch.nn.functional.interpolate(
            density_map, size=(x.shape[2], x.shape[3]),
            mode="bilinear", align_corners=False
        )
        return density_map

    def predict_count(self, x):
        """
        Predict crowd count from input image.

        Args:
            x: Input tensor of shape (B, 3, H, W)

        Returns:
            count: Estimated crowd count
            density_map: Predicted density map
        """
        density_map = self.forward(x)
        count = density_map.sum(dim=(1, 2, 3))
        return count, density_map


def load_model(config, device=None):
    """Load the CSRNet model from config."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CSRNet(pretrained_backbone=config["model"]["pretrained_backbone"])
    model = model.to(device)

    return model


def load_trained_model(config, device=None):
    """Load a trained model checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CSRNet(pretrained_backbone=False)
    checkpoint_path = config["model"]["best_model_path"]

    if Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}")
        print("Using untrained model.")

    model = model.to(device)
    model.eval()
    return model
