"""
Dataset loader for CPED-7 Chinese Painting Emotion Dataset
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import json
import random
import numpy as np


class CPED7Dataset(Dataset):
    """CPED-7 Chinese Painting Emotion Dataset"""

    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Root directory of CPED-7 dataset
            split: 'train', 'val', or 'test'
            transform: Optional transform to be applied on images
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        # Emotion categories (from manuscript Table 1)
        self.categories = [
            'tranquility', 'melancholy', 'vigor', 'elegance',
            'desolation', 'joy', 'solemnity'
        ]
        self.class_to_idx = {cat: idx for idx, cat in enumerate(self.categories)}

        # Load dataset info
        info_path = os.path.join(root_dir, 'dataset_info.json')
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                self.dataset_info = json.load(f)

        # Load image paths and labels
        self.samples = []
        split_dir = os.path.join(root_dir, split)

        for category in self.categories:
            category_dir = os.path.join(split_dir, category)
            if not os.path.exists(category_dir):
                continue

            for img_name in os.listdir(category_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(category_dir, img_name)
                    label = self.class_to_idx[category]
                    self.samples.append((img_path, label))

        print(f"Loaded {len(self.samples)} images for {split} split")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_weights(self):
        """Calculate class weights for weighted loss (due to class imbalance)"""
        class_counts = [0] * len(self.categories)
        for _, label in self.samples:
            class_counts[label] += 1

        total = sum(class_counts)
        weights = [total / (len(self.categories) * count) if count > 0 else 0
                   for count in class_counts]
        return torch.FloatTensor(weights)


def get_transforms(split='train', img_size=448):
    """
    Get data transforms based on manuscript specifications

    Augmentation from manuscript:
    - Random horizontal flip (p=0.5)
    - Random rotation (±15 degrees)
    - Color jittering (brightness and contrast: [0.8, 1.2])
    """
    if split == 'train':
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

    return transform


def create_dataloaders(data_dir, batch_size=32, num_workers=4, img_size=448):
    """Create train, validation, and test dataloaders"""

    # Create datasets
    train_dataset = CPED7Dataset(
        data_dir,
        split='train',
        transform=get_transforms('train', img_size)
    )

    val_dataset = CPED7Dataset(
        data_dir,
        split='val',
        transform=get_transforms('val', img_size)
    )

    test_dataset = CPED7Dataset(
        data_dir,
        split='test',
        transform=get_transforms('test', img_size)
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_dataset.get_class_weights()


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    # Test dataset loading
    set_seed(42)

    data_dir = '../data/CPED-7'
    if os.path.exists(data_dir):
        train_loader, val_loader, test_loader, class_weights = create_dataloaders(
            data_dir, batch_size=8
        )

        print(f"\nDataset Statistics:")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        print(f"Class weights: {class_weights}")

        # Test loading a batch
        images, labels = next(iter(train_loader))
        print(f"\nBatch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
    else:
        print(f"Dataset directory not found: {data_dir}")
        print("Please run scripts/prepare_dataset.py first")
