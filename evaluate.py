"""
Evaluation script for Chinese Painting Emotion Classification
"""

import os
import sys
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.attention_cnn_transformer import create_model
from utils.dataset import create_dataloaders, set_seed
from config import *


class Evaluator:
    def __init__(self, model, test_loader, device):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.categories = EMOTION_CATEGORIES

    def evaluate(self):
        """Evaluate model on test set"""
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        print("Evaluating on test set...")
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader):
                images = images.to(self.device)

                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)

                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        return all_preds, all_labels, all_probs

    def calculate_metrics(self, preds, labels):
        """Calculate evaluation metrics"""
        # Overall accuracy
        accuracy = accuracy_score(labels, preds) * 100

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average=None
        )

        # Weighted metrics (for imbalanced dataset)
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted'
        )

        # Confusion matrix
        cm = confusion_matrix(labels, preds)

        metrics = {
            'accuracy': accuracy,
            'weighted_accuracy': accuracy,  # Same as accuracy for this case
            'weighted_precision': weighted_precision * 100,
            'weighted_recall': weighted_recall * 100,
            'weighted_f1': weighted_f1 * 100,
            'per_class': {
                self.categories[i]: {
                    'precision': precision[i] * 100,
                    'recall': recall[i] * 100,
                    'f1': f1[i] * 100,
                    'support': int(support[i])
                }
                for i in range(len(self.categories))
            },
            'confusion_matrix': cm.tolist()
        }

        return metrics

    def print_results(self, metrics):
        """Print evaluation results"""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)

        print(f"\nOverall Accuracy: {metrics['accuracy']:.2f}%")
        print(f"Weighted Precision: {metrics['weighted_precision']:.2f}%")
        print(f"Weighted Recall: {metrics['weighted_recall']:.2f}%")
        print(f"Weighted F1-Score: {metrics['weighted_f1']:.2f}%")

        print("\nPer-Class Performance:")
        print("-"*60)
        for category, scores in metrics['per_class'].items():
            print(f"{category:12s} | P: {scores['precision']:5.2f}% | "
                  f"R: {scores['recall']:5.2f}% | F1: {scores['f1']:5.2f}% | "
                  f"N: {scores['support']:4d}")

        print("\n" + "="*60)
        print(f"Expected Accuracy (from manuscript): {EXPECTED_ACCURACY*100:.1f}%")
        print(f"Achieved Accuracy: {metrics['accuracy']:.2f}%")
        print("="*60)

    def plot_confusion_matrix(self, cm, save_path='results/confusion_matrix.png'):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.categories,
                    yticklabels=self.categories)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved: {save_path}")
        plt.close()

    def plot_per_class_performance(self, metrics, save_path='results/per_class_performance.png'):
        """Plot per-class performance"""
        categories = list(metrics['per_class'].keys())
        precision = [metrics['per_class'][cat]['precision'] for cat in categories]
        recall = [metrics['per_class'][cat]['recall'] for cat in categories]
        f1 = [metrics['per_class'][cat]['f1'] for cat in categories]

        x = np.arange(len(categories))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, precision, width, label='Precision')
        ax.bar(x, recall, width, label='Recall')
        ax.bar(x + width, f1, width, label='F1-Score')

        ax.set_ylabel('Score (%)')
        ax.set_title('Per-Class Performance')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Per-class performance plot saved: {save_path}")
        plt.close()

    def compare_with_baselines(self, accuracy):
        """Compare with baseline models from manuscript Table 3"""
        print("\n" + "="*60)
        print("COMPARISON WITH BASELINES (Table 3)")
        print("="*60)

        baselines = {
            'ResNet-50': 82.3,
            'ResNet-101': 84.1,
            'EfficientNet-B4': 85.2,
            'ViT-B/16': 86.8,
            'Swin-T': 85.9,
            'DeiT-B': 87.1,
            'ConvNeXt-T': 86.5,
            'CvT-13': 85.4,
            'Ours': accuracy
        }

        for model_name, acc in baselines.items():
            marker = " <-- Our Model" if model_name == 'Ours' else ""
            print(f"{model_name:15s}: {acc:5.2f}%{marker}")

        print("="*60)


def main():
    # Set random seed
    set_seed(RANDOM_SEED)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    print("Loading dataset...")
    data_dir = 'data/CPED-7'
    _, _, test_loader, _ = create_dataloaders(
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

    # Load checkpoint
    checkpoint_path = 'checkpoints/best_model.pth'
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint['epoch']} "
              f"with validation accuracy {checkpoint['accuracy']:.2f}%")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Using randomly initialized model")

    # Create evaluator
    evaluator = Evaluator(model, test_loader, device)

    # Evaluate
    preds, labels, probs = evaluator.evaluate()

    # Calculate metrics
    metrics = evaluator.calculate_metrics(preds, labels)

    # Print results
    evaluator.print_results(metrics)

    # Plot confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    evaluator.plot_confusion_matrix(cm)

    # Plot per-class performance
    evaluator.plot_per_class_performance(metrics)

    # Compare with baselines
    evaluator.compare_with_baselines(metrics['accuracy'])

    # Save metrics
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    metrics_path = os.path.join(results_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved: {metrics_path}")


if __name__ == '__main__':
    main()
