"""
Training script for Chinese Painting Emotion Classification
Implements training strategy as described in the manuscript
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import json
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.attention_cnn_transformer import create_model
from utils.dataset import create_dataloaders, set_seed
from utils.losses import CombinedLoss, compute_class_weights
from config import *


class Trainer:
    def __init__(self, model, train_loader, val_loader, class_weights, device):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Loss function: Focal Loss + Center Loss (as in manuscript)
        self.criterion = CombinedLoss(
            num_classes=NUM_CLASSES,
            feat_dim=1024,  # As specified in manuscript
            class_weights=class_weights.to(device),
            focal_alpha=FOCAL_ALPHA,
            focal_gamma=FOCAL_GAMMA,
            center_lambda=CENTER_LOSS_WEIGHT,
            center_lr=CENTER_LOSS_LR
        ).to(device)

        # Differential learning rates (as in manuscript)
        # Transformer branch: 1e-4, CNN backbone: 5e-5
        cnn_params = []
        transformer_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if 'cnn_features' in name or 'multi_scale_stem' in name or 'stem' in name:
                cnn_params.append(param)
            elif 'transformer' in name:
                transformer_params.append(param)
            else:
                other_params.append(param)

        # Optimizer: AdamW with differential learning rates
        self.optimizer = optim.AdamW([
            {'params': cnn_params, 'lr': LEARNING_RATE_CNN},
            {'params': transformer_params, 'lr': LEARNING_RATE_TRANSFORMER},
            {'params': other_params, 'lr': LEARNING_RATE_TRANSFORMER}
        ], weight_decay=WEIGHT_DECAY, betas=BETAS, eps=EPSILON)

        # Learning rate scheduler: Cosine Annealing with Warm Restarts
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=T_0,
            T_mult=T_MULT,
            eta_min=ETA_MIN
        )

        # Gradient accumulation steps (effective batch size = 128)
        self.accumulation_steps = GRADIENT_ACCUMULATION_STEPS

        # Gradient clipping
        self.max_grad_norm = GRADIENT_CLIP_NORM

        # Mixed precision training (AMP) as in manuscript
        self.use_amp = USE_AMP and device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

        # Early stopping (patience=20 based on validation loss, as in manuscript)
        self.early_stopping_patience = EARLY_STOPPING_PATIENCE
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # Tensorboard writer
        self.writer = SummaryWriter(LOG_DIR)

        # Best model tracking
        self.best_acc = 0.0
        self.best_epoch = 0

        # Training history
        self.history = {
            'train_loss': [],
            'train_focal_loss': [],
            'train_center_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr_cnn': [],
            'lr_transformer': []
        }

    def train_epoch(self, epoch):
        """Train for one epoch with gradient accumulation and AMP"""
        self.model.train()
        self.criterion.train()

        running_loss = 0.0
        running_focal_loss = 0.0
        running_center_loss = 0.0
        correct = 0
        total = 0

        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{NUM_EPOCHS} [Train]')
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)

            # Forward pass with AMP (mixed precision as in manuscript)
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                outputs, features = self.model(images, return_features=True)
                loss, focal_loss, center_loss = self.criterion(outputs, features, labels)
                loss = loss / self.accumulation_steps

            # Backward pass with scaler
            self.scaler.scale(loss).backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # Statistics
            running_loss += loss.item() * self.accumulation_steps
            running_focal_loss += focal_loss.item()
            running_center_loss += center_loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_focal = running_focal_loss / len(self.train_loader)
        epoch_center = running_center_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_focal, epoch_center, epoch_acc

    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()
        self.criterion.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch}/{NUM_EPOCHS} [Val]')
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs, features = self.model(images, return_features=True)
                loss, _, _ = self.criterion(outputs, features, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({
                    'loss': running_loss / len(self.val_loader),
                    'acc': 100. * correct / total
                })

        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def save_checkpoint(self, epoch, acc, is_best=False):
        """Save model checkpoint"""
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'accuracy': acc,
            'history': self.history
        }

        # Save regular checkpoint
        if epoch % SAVE_FREQUENCY == 0:
            path = os.path.join(CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
            torch.save(checkpoint, path)
            print(f"Checkpoint saved: {path}")

        # Save best model
        if is_best:
            path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
            torch.save(checkpoint, path)
            print(f"Best model saved: {path} (Acc: {acc:.2f}%)")

    def train(self):
        """Main training loop"""
        print("="*60)
        print("Training Attention-Guided CNN-Transformer Model")
        print("As described in the manuscript")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Epochs: {NUM_EPOCHS}")
        print(f"Batch size: {BATCH_SIZE} (effective: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS})")
        print(f"Learning rate (CNN): {LEARNING_RATE_CNN}")
        print(f"Learning rate (Transformer): {LEARNING_RATE_TRANSFORMER}")
        print(f"Weight decay: {WEIGHT_DECAY}")
        print(f"Mixed precision (AMP): {self.use_amp}")
        print(f"Early stopping patience: {self.early_stopping_patience}")
        print(f"Expected accuracy: {EXPECTED_ACCURACY*100:.1f}%")
        print("="*60)

        for epoch in range(1, NUM_EPOCHS + 1):
            # Train
            train_loss, train_focal, train_center, train_acc = self.train_epoch(epoch)

            # Validate
            val_loss, val_acc = self.validate(epoch)

            # Update learning rate (warm restart every T_0 epochs)
            self.scheduler.step()

            # Get current learning rates
            lr_cnn = self.optimizer.param_groups[0]['lr']
            lr_transformer = self.optimizer.param_groups[1]['lr']

            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_focal_loss'].append(train_focal)
            self.history['train_center_loss'].append(train_center)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr_cnn'].append(lr_cnn)
            self.history['lr_transformer'].append(lr_transformer)

            # Tensorboard logging
            self.writer.add_scalar('Loss/train_total', train_loss, epoch)
            self.writer.add_scalar('Loss/train_focal', train_focal, epoch)
            self.writer.add_scalar('Loss/train_center', train_center, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('LR/cnn', lr_cnn, epoch)
            self.writer.add_scalar('LR/transformer', lr_transformer, epoch)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
            print(f"Train Loss: {train_loss:.4f} (Focal: {train_focal:.4f}, Center: {train_center:.4f}) | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"LR (CNN): {lr_cnn:.6f} | LR (Transformer): {lr_transformer:.6f}")

            # Save checkpoint
            is_best = val_acc > self.best_acc
            if is_best:
                self.best_acc = val_acc
                self.best_epoch = epoch

            self.save_checkpoint(epoch, val_acc, is_best)

            # Early stopping based on validation loss (patience=20 as in manuscript)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"\nEarly stopping triggered at epoch {epoch} "
                          f"(no improvement for {self.early_stopping_patience} epochs)")
                    break

            print("-"*60)

        print("\n" + "="*60)
        print("Training Completed!")
        print(f"Best Validation Accuracy: {self.best_acc:.2f}% (Epoch {self.best_epoch})")
        print(f"Expected Accuracy (from manuscript): {EXPECTED_ACCURACY*100:.1f}%")
        print("="*60)

        # Save training history
        history_path = os.path.join(CHECKPOINT_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        self.writer.close()


def main():
    # Set random seed
    set_seed(RANDOM_SEED)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    print("Loading dataset...")
    data_dir = 'data/CPED-7'
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        data_dir,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        img_size=IMAGE_SIZE
    )

    # Create model
    print("Creating model...")
    model = create_model(
        num_classes=NUM_CLASSES,
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        cnn_backbone=CNN_BACKBONE,
        transformer_dim=TRANSFORMER_DIM,
        transformer_depth=TRANSFORMER_DEPTH,
        transformer_heads=TRANSFORMER_HEADS
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, class_weights, device)

    # Train
    trainer.train()


if __name__ == '__main__':
    main()
