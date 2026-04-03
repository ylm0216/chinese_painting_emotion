"""
Loss functions for Chinese Painting Emotion Classification
Implements Focal Loss and Center Loss as described in the manuscript
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance

    As described in manuscript equation (10):
    L_focal = Σ w_i * α_i * (1 - p_i)^γ * log(p_i)

    Args:
        alpha: Balancing factor (default: 1.0)
        gamma: Focusing parameter (default: 2.0)
        class_weights: Per-class weights for handling imbalance
    """
    def __init__(self, alpha=1.0, gamma=2.0, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predicted logits [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
        """
        # Get probabilities
        probs = F.softmax(inputs, dim=1)

        # Get probability of true class
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()
        pt = (probs * targets_one_hot).sum(dim=1)  # p_i in equation

        # Compute focal term: (1 - p_i)^γ
        focal_weight = (1 - pt) ** self.gamma

        # Compute cross entropy: -log(p_i)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')

        # Apply class weights if provided
        if self.class_weights is not None:
            weight_t = self.class_weights[targets]
            focal_loss = weight_t * self.alpha * focal_weight * ce_loss
        else:
            focal_loss = self.alpha * focal_weight * ce_loss

        return focal_loss.mean()


class CenterLoss(nn.Module):
    """
    Center Loss for enhancing intra-class compactness

    As described in manuscript equation (11):
    L_center = (1/2) * Σ ||f_j - c_y_j||^2

    Args:
        num_classes: Number of emotion categories (7)
        feat_dim: Dimension of deep features (1024)
        lambda_c: Weight for center loss (default: 0.003 as in manuscript)
    """
    def __init__(self, num_classes, feat_dim, lambda_c=0.003):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.lambda_c = lambda_c

        # Initialize class centers
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.xavier_uniform_(self.centers)

    def forward(self, features, labels):
        """
        Args:
            features: Deep features [batch_size, feat_dim]
            labels: Ground truth labels [batch_size]
        """
        batch_size = features.size(0)

        # Get centers for each sample
        centers_batch = self.centers[labels]  # [batch_size, feat_dim]

        # Compute L2 distance: ||f_j - c_y_j||^2
        diff = features - centers_batch
        loss = 0.5 * (diff ** 2).sum() / batch_size

        return loss

    def update_centers(self, features, labels, alpha=0.5):
        """
        Update class centers using moving average

        Args:
            features: Deep features [batch_size, feat_dim]
            labels: Ground truth labels [batch_size]
            alpha: Learning rate for center updates (default: 0.5 as in manuscript)
        """
        with torch.no_grad():
            for label in labels.unique():
                mask = labels == label
                if mask.sum() > 0:
                    # Compute mean of features for this class
                    class_features = features[mask]
                    delta_c = class_features.mean(dim=0) - self.centers[label]
                    # Update center with moving average
                    self.centers[label] += alpha * delta_c


class CombinedLoss(nn.Module):
    """
    Combined Focal Loss and Center Loss

    As described in manuscript equation (12):
    L_total = L_focal + λ * L_center

    Args:
        num_classes: Number of emotion categories (7)
        feat_dim: Dimension of deep features (1024)
        class_weights: Per-class weights for focal loss
        focal_alpha: Focal loss alpha parameter (default: 1.0)
        focal_gamma: Focal loss gamma parameter (default: 2.0)
        center_lambda: Weight for center loss (default: 0.003)
        center_lr: Learning rate for center updates (default: 0.5)
    """
    def __init__(self, num_classes, feat_dim, class_weights=None,
                 focal_alpha=1.0, focal_gamma=2.0,
                 center_lambda=0.003, center_lr=0.5):
        super().__init__()

        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma,
                                    class_weights=class_weights)
        self.center_loss = CenterLoss(num_classes, feat_dim, lambda_c=center_lambda)
        self.center_lr = center_lr

    def forward(self, logits, features, labels):
        """
        Args:
            logits: Predicted logits [batch_size, num_classes]
            features: Deep features before classification [batch_size, feat_dim]
            labels: Ground truth labels [batch_size]

        Returns:
            total_loss: Combined loss
            focal_loss_value: Focal loss component (for logging)
            center_loss_value: Center loss component (for logging)
        """
        # Compute focal loss
        focal_loss_value = self.focal_loss(logits, labels)

        # Compute center loss
        center_loss_value = self.center_loss(features, labels)

        # Combined loss
        total_loss = focal_loss_value + self.center_loss.lambda_c * center_loss_value

        # Update centers (in training mode)
        if self.training:
            self.center_loss.update_centers(features, labels, alpha=self.center_lr)

        return total_loss, focal_loss_value, center_loss_value


def compute_class_weights(class_counts, num_classes):
    """
    Compute class weights for handling imbalance

    As described in manuscript:
    w_i = N / (C * n_i)

    Args:
        class_counts: List or tensor of sample counts per class
        num_classes: Total number of classes

    Returns:
        weights: Tensor of class weights
    """
    if isinstance(class_counts, list):
        class_counts = torch.tensor(class_counts, dtype=torch.float32)

    total_samples = class_counts.sum()
    weights = total_samples / (num_classes * class_counts)

    return weights


if __name__ == '__main__':
    # Test the loss functions
    batch_size = 8
    num_classes = 7
    feat_dim = 1024

    # Create dummy data
    logits = torch.randn(batch_size, num_classes)
    features = torch.randn(batch_size, feat_dim)
    labels = torch.randint(0, num_classes, (batch_size,))

    # Test Focal Loss
    focal_loss = FocalLoss(alpha=1.0, gamma=2.0)
    fl = focal_loss(logits, labels)
    print(f"Focal Loss: {fl.item():.4f}")

    # Test Center Loss
    center_loss = CenterLoss(num_classes, feat_dim)
    cl = center_loss(features, labels)
    print(f"Center Loss: {cl.item():.4f}")

    # Test Combined Loss
    combined_loss = CombinedLoss(num_classes, feat_dim)
    total, fl_val, cl_val = combined_loss(logits, features, labels)
    print(f"Total Loss: {total.item():.4f}")
    print(f"  - Focal: {fl_val.item():.4f}")
    print(f"  - Center: {cl_val.item():.4f}")

    # Test class weights computation
    class_counts = [2145, 1234, 987, 1456, 756, 892, 372]  # From manuscript
    weights = compute_class_weights(class_counts, num_classes)
    print(f"\nClass weights: {weights}")
