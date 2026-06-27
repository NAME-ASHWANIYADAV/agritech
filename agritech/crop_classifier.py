"""Pixel-level multi-crop type classification using temporal phenology.

Implements two classification strategies:
1. Rule-based phenological thresholding (baseline, works on GEE server-side)
2. Temporal 1D-CNN classifier (advanced, runs on exported feature stacks)

Extends the existing wheat-only phenology mask (gee.py) to multi-class
crop identification: Wheat, Mustard, Rice, Sugarcane, Fallow, Other.

Key Innovation: CIre temporal trajectory (ΔCIre) as wheat-mustard separator
— validated in our published paper (IJCACI 2026, Yadav et al.).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agritech.config import CROP_CLASSES, GROWTH_STAGES

try:
    import ee
except ImportError:
    ee = None

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ======================================================================
# Strategy 1: Rule-Based Phenological Classification (GEE Server-Side)
# ======================================================================


def classify_rabi_crops_rules(
    ndvi_pre, ndvi_peak, ndvi_late, ndvi_max,
    evi_peak, lswi_peak,
    cire_pre, cire_peak, cire_change,
    ndre_peak, mtci_peak, psri_late,
    dprvi, vh_vv_peak, vh_adjusted,
):
    """Multi-class Rabi crop classification using phenological rules.

    Uses temporal spectral signatures to distinguish:
    - Wheat: Late peak (Jan-Feb), positive ΔCIre, high LSWI
    - Mustard: Early peak (Dec), NEGATIVE ΔCIre, yellow flowers
    - Sugarcane: Persistent high NDVI, no senescence
    - Fallow: Low NDVI, high BSI

    Returns an ee.Image with pixel values = crop class IDs.
    """
    amplitude = ndvi_peak.subtract(ndvi_pre)
    senescence = ndvi_peak.subtract(ndvi_late)

    # ---- WHEAT: Jan-Feb peak, rising chlorophyll, irrigated ----
    # Uses same logic as existing _phenology_wheat_mask + CIre innovation
    wheat_mask = (
        ndvi_peak.gt(0.42)
        .And(ndvi_max.gt(0.46))
        .And(ndvi_pre.lt(0.30))
        .And(amplitude.gt(0.20))
        .And(senescence.gt(0.10))
        .And(evi_peak.gt(0.22))
        .And(lswi_peak.gt(-0.05))
        # KEY INNOVATION: CIre temporal trajectory (our paper's contribution)
        .And(cire_change.gt(0.0))  # Wheat: RISING chlorophyll Nov→Feb
    )

    # ---- MUSTARD: Dec peak, declining chlorophyll, early flowering ----
    # Inverse of wheat temporal signature
    mustard_mask = (
        ndvi_pre.gt(0.30)              # Already green in Nov-Dec
        .And(cire_change.lt(-0.02))    # CIre DECLINING (our discovery!)
        .And(ndvi_peak.lt(ndvi_pre.add(0.10)))  # Feb not much higher than Nov
        .And(evi_peak.gt(0.15))        # Still actively growing
        .And(psri_late.gt(0.05))       # Early senescence/yellowing
        .And(wheat_mask.Not())         # Not already classified as wheat
    )

    # ---- SUGARCANE: Persistent high NDVI across ALL seasons ----
    sugarcane_mask = (
        ndvi_pre.gt(0.45)              # High in Nov (still growing)
        .And(ndvi_peak.gt(0.50))       # High in Jan-Feb
        .And(ndvi_late.gt(0.45))       # STILL high in Mar-Apr (no harvest!)
        .And(amplitude.lt(0.15))       # No dramatic seasonal change
        .And(lswi_peak.gt(0.10))       # High moisture content
        .And(wheat_mask.Not())
        .And(mustard_mask.Not())
    )

    # ---- FALLOW / BARE SOIL: Low vegetation ----
    fallow_mask = (
        ndvi_peak.lt(0.20)
        .And(ndvi_max.lt(0.25))
        .And(wheat_mask.Not())
        .And(mustard_mask.Not())
        .And(sugarcane_mask.Not())
    )

    # ---- OTHER CROP: Active vegetation but doesn't match above ----
    other_mask = (
        ndvi_peak.gt(0.25)
        .And(wheat_mask.Not())
        .And(mustard_mask.Not())
        .And(sugarcane_mask.Not())
        .And(fallow_mask.Not())
    )

    # Combine into single classified image
    classified = (
        ee.Image(CROP_CLASSES["fallow"])
        .where(wheat_mask, CROP_CLASSES["wheat"])
        .where(mustard_mask, CROP_CLASSES["mustard"])
        .where(sugarcane_mask, CROP_CLASSES["sugarcane"])
        .where(other_mask, CROP_CLASSES["other_crop"])
        .where(fallow_mask, CROP_CLASSES["fallow"])
        .rename("crop_type")
        .toUint8()
    )

    return classified


def classify_kharif_crops_rules(
    vh_pre, vh_peak, vh_late,
    vv_pre, vv_peak, vv_late,
    ndvi_peak_optical=None,
):
    """Kharif (monsoon) crop classification using SAR-only approach.

    During monsoon, optical data is unreliable due to cloud cover.
    SAR penetrates clouds → SAR is the primary sensor for Kharif.

    Rice paddy has a distinctive SAR temporal signature:
    - Pre-monsoon: Low VH (bare/flooded field)
    - Transplanting: VH rises sharply (vegetation growing in water)
    - Peak: High VH (dense canopy)
    - Harvest: VH drops

    Returns an ee.Image with pixel values = crop class IDs.
    """
    # VH temporal dynamics
    vh_rise = vh_peak.subtract(vh_pre)    # Growth signal
    vh_drop = vh_peak.subtract(vh_late)   # Harvest signal

    # DpRVI from peak season
    vv_peak_lin = ee.Image(10).pow(vv_peak.divide(10))
    vh_peak_lin = ee.Image(10).pow(vh_peak.divide(10))
    dprvi_peak = vh_peak_lin.multiply(4).divide(
        vv_peak_lin.add(vh_peak_lin).max(0.0001)
    )

    # VH/VV ratio at peak
    vh_vv = vh_peak.subtract(vv_peak)

    # ---- RICE PADDY: Distinctive flood → growth → harvest cycle ----
    rice_mask = (
        vh_pre.lt(-18)             # Low VH pre-monsoon (flooded/bare)
        .And(vh_rise.gt(3))        # Strong VH rise (3+ dB growth)
        .And(vh_peak.gt(-14))      # Moderate-high VH at peak
        .And(vh_drop.gt(2))        # VH drops at harvest
        .And(dprvi_peak.gt(0.3))   # Active vegetation at peak
    )

    # ---- COTTON: Moderate, sustained backscatter ----
    cotton_mask = (
        vh_peak.gt(-16)
        .And(vh_peak.lt(-10))
        .And(vh_rise.gt(1))
        .And(vh_rise.lt(5))        # Moderate growth (not as dramatic as rice)
        .And(vh_vv.gt(-12))
        .And(rice_mask.Not())
    )

    # ---- FALLOW during Kharif ----
    fallow_mask = (
        vh_peak.lt(-20)
        .And(vh_rise.lt(1))
        .And(rice_mask.Not())
        .And(cotton_mask.Not())
    )

    classified = (
        ee.Image(CROP_CLASSES["other_crop"])
        .where(rice_mask, CROP_CLASSES["rice"])
        .where(cotton_mask, CROP_CLASSES["cotton"])
        .where(fallow_mask, CROP_CLASSES["fallow"])
        .rename("crop_type")
        .toUint8()
    )

    return classified


# ======================================================================
# Strategy 2: Temporal 1D-CNN Classifier (Runs on Exported Data)
# ======================================================================


class TemporalCropCNN(nn.Module):
    """Lightweight 1D-CNN for pixel-level crop classification.

    Input: Temporal feature vector [T × C] where:
        T = number of time steps (3 seasonal windows)
        C = number of features per time step (15 features)

    Architecture: 1D Conv → BatchNorm → ReLU → Conv → Pool → FC → Softmax
    """

    def __init__(
        self,
        n_features: int = 15,
        n_timesteps: int = 3,
        n_classes: int = 7,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.n_features = n_features
        self.n_timesteps = n_timesteps

        # Temporal convolution layers
        self.conv1 = nn.Conv1d(n_features, hidden_dim, kernel_size=2, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=2, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)

        # Channel attention (inspired by ECA-Net)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim * 2),
            nn.Sigmoid(),
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape [B, C, T] where
               B=batch, C=features, T=timesteps

        Returns:
            Logits of shape [B, n_classes]
        """
        # Temporal convolution
        out = torch.relu(self.bn1(self.conv1(x)))
        out = torch.relu(self.bn2(self.conv2(out)))

        # Channel attention
        attn = self.channel_attn(out).unsqueeze(-1)
        out = out * attn

        # Classification
        logits = self.classifier(out)
        return logits


def train_temporal_cnn(
    features: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 7,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 256,
    val_split: float = 0.2,
) -> Tuple[TemporalCropCNN, Dict]:
    """Train the temporal CNN on labeled pixel data.

    Args:
        features: Array of shape [N, C, T] — N pixels, C features, T timesteps
        labels: Array of shape [N] — crop class labels
        n_classes: Number of crop classes
        epochs: Training epochs
        lr: Learning rate
        batch_size: Batch size
        val_split: Validation split ratio

    Returns:
        Trained model and training history dict
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for CNN classifier. Install: pip install torch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Split train/val
    n = len(features)
    indices = np.random.permutation(n)
    n_val = int(n * val_split)
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    X_train = torch.FloatTensor(features[train_idx]).to(device)
    y_train = torch.LongTensor(labels[train_idx]).to(device)
    X_val = torch.FloatTensor(features[val_idx]).to(device)
    y_val = torch.LongTensor(labels[val_idx]).to(device)

    # Handle class imbalance with weighted loss
    class_counts = np.bincount(labels, minlength=n_classes).astype(float)
    class_counts[class_counts == 0] = 1.0
    weights = 1.0 / class_counts
    weights = weights / weights.sum() * n_classes
    class_weights = torch.FloatTensor(weights).to(device)

    n_features = features.shape[1]
    n_timesteps = features.shape[2]
    model = TemporalCropCNN(n_features, n_timesteps, n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train))
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(X_train), batch_size):
            batch_idx = perm[i : i + batch_size]
            xb, yb = X_train[batch_idx], y_train[batch_idx]

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == y_val).float().mean().item()

        history["train_loss"].append(epoch_loss / max(n_batches, 1))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 10 == 0:
            print(
                f"[CNN] Epoch {epoch+1}/{epochs} — "
                f"Train Loss: {epoch_loss/max(n_batches,1):.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

    return model, history


def predict_pixels(
    model: TemporalCropCNN,
    features: np.ndarray,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predict crop classes for pixel feature arrays.

    Args:
        model: Trained TemporalCropCNN
        features: Array [N, C, T]

    Returns:
        Predicted class labels [N]
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch required")

    device = next(model.parameters()).device
    model.eval()
    preds = []

    with torch.no_grad():
        for i in range(0, len(features), batch_size):
            xb = torch.FloatTensor(features[i : i + batch_size]).to(device)
            logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())

    return np.concatenate(preds)


# ======================================================================
# Pseudo-Label Generation for CNN Training
# ======================================================================


def generate_pseudo_labels(
    rule_classified: np.ndarray,
    confidence_mask: Optional[np.ndarray] = None,
    min_confidence: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate training labels from rule-based classification.

    Uses high-confidence rule-based predictions as pseudo-labels
    for training the CNN classifier.

    Args:
        rule_classified: Pixel-level classification from rule-based method [H, W]
        confidence_mask: Optional confidence scores [H, W], range 0-1
        min_confidence: Minimum confidence to use as training label

    Returns:
        Tuple of (valid_indices, labels) for CNN training
    """
    flat = rule_classified.flatten()

    if confidence_mask is not None:
        conf_flat = confidence_mask.flatten()
        valid = conf_flat >= min_confidence
    else:
        # Use all pixels with a valid class
        valid = flat >= 0

    valid_idx = np.where(valid)[0]
    labels = flat[valid_idx]

    return valid_idx, labels
