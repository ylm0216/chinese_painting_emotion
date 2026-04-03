# Attention-Guided CNN-Transformer Hybrid Model for Emotion Classification in Traditional Chinese Paintings

Official implementation of the paper "An Improved Attention Guided Convolutional Neural Network and Transformer Hybrid Model for Emotion Classification in Traditional Chinese Paintings".

## Abstract

Traditional Chinese paintings pose unique challenges for computational emotion analysis due to culturally-specific aesthetic principles. This repository implements an attention-guided CNN-Transformer hybrid model that integrates local feature extraction with global contextual modeling. The architecture employs spatial, channel, and cross-attention modules to fuse CNN-extracted brushwork details with Transformer-captured compositional relationships.

**Key Results:**
- **91.4% classification accuracy** on CPED-7 dataset (7,842 traditional Chinese paintings)
- Outperforms ResNet-101 (84.1%), DeiT-B (87.1%), and ConvNeXt-T (86.5%)
- Seven emotion categories: tranquility, melancholy, vigor, elegance, desolation, joy, and solemnity

## Model Architecture

The proposed model consists of:

1. **Multi-scale CNN Stem**: Three parallel 3×3 convolutions with dilation rates (1, 2, 3) for capturing multi-scale brushwork patterns
2. **CNN Branch**: Modified ResNet-50 backbone for local feature extraction
3. **Transformer Branch**: 12-layer Vision Transformer (768-dim, 12 heads) for global context modeling
4. **Attention-Guided Fusion**: Spatial, channel, and cross-attention mechanisms for adaptive feature integration
5. **Classification Head**: 1024-dimensional fused features mapped to 7 emotion categories

## Requirements

```bash
Python >= 3.8
PyTorch >= 2.0.0
torchvision >= 0.15.0
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

### CPED-7 (Chinese Painting Emotion Dataset)

- **Total samples**: 7,842 traditional Chinese paintings
- **Emotion categories**: 7 (tranquility, melancholy, vigor, elegance, desolation, joy, solemnity)
- **Split**: 70% train / 15% validation / 15% test
- **Source**: Palace Museum, National Museum of China, and provincial museum collections
- **Annotation**: Expert annotators with formal training in Chinese art history (Fleiss' κ = 0.783)

**Distribution:**

| Emotion Category | Samples | Percentage |
|-----------------|---------|------------|
| Tranquility | 2,145 | 27.4% |
| Melancholy | 1,234 | 15.7% |
| Vigor | 987 | 12.6% |
| Elegance | 1,456 | 18.6% |
| Desolation | 756 | 9.6% |
| Joy | 892 | 11.4% |
| Solemnity | 372 | 4.7% |
| **Total** | **7,842** | **100%** |

### Sample Dataset

This repository includes 74 sample images from the Metropolitan Museum of Art (Open Access) for code testing and validation. The complete CPED-7 dataset is available upon request for academic research purposes.

**To request the full dataset:**
1. Contact the authors via email
2. Provide institutional affiliation and research purpose
3. Agree to dataset usage terms

## Training

### Configuration

Key hyperparameters (as specified in the manuscript):

```python
# Model
IMAGE_SIZE = 448
PATCH_SIZE = 16
CNN_BACKBONE = "resnet50"
TRANSFORMER_DIM = 768
TRANSFORMER_DEPTH = 12
TRANSFORMER_HEADS = 12

# Training
BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 128
LEARNING_RATE_CNN = 5e-5
LEARNING_RATE_TRANSFORMER = 1e-4
WEIGHT_DECAY = 0.05
NUM_EPOCHS = 200

# Loss Function
LOSS = "Focal Loss + Center Loss"
FOCAL_GAMMA = 2.0
CENTER_LOSS_WEIGHT = 0.003

# Regularization
DROPOUT_TRANSFORMER = 0.1
DROPOUT_CLASSIFIER = 0.3
STOCHASTIC_DEPTH = 0.2
LABEL_SMOOTHING = 0.1
GRADIENT_CLIP_NORM = 1.0
```

### Training Command

```bash
python train.py
```

Training details:
- **Optimizer**: AdamW with differential learning rates
- **LR Scheduler**: Cosine annealing with warm restarts (T_0=30 epochs)
- **Data Augmentation**: Random horizontal flip (p=0.5), rotation (±15°), color jitter ([0.8, 1.2])
- **Hardware**: NVIDIA V100 GPU (32GB)
- **Training Time**: ~31 minutes per epoch

## Evaluation

```bash
python evaluate.py
```

Evaluation metrics:
- Overall accuracy
- Weighted precision, recall, F1-score
- Per-class performance
- Confusion matrix
- Matthews Correlation Coefficient (MCC)

### Expected Results

| Model | Accuracy (%) |
|-------|-------------|
| ResNet-50 | 82.3±0.8 |
| ResNet-101 | 84.1±0.7 |
| EfficientNet-B4 | 85.2±0.6 |
| ViT-B/16 | 86.8±0.5 |
| Swin-T | 85.9±0.6 |
| DeiT-B | 87.1±0.5 |
| ConvNeXt-T | 86.5±0.5 |
| CvT-13 | 85.4±0.6 |
| **Ours** | **91.4±0.3** |

## Project Structure

```
chinese_painting_emotion/
├── models/
│   └── attention_cnn_transformer.py    # Model architecture
├── utils/
│   ├── dataset.py                      # Data loading and augmentation
│   └── losses.py                       # Focal Loss and Center Loss
├── scripts/
│   ├── download_and_organize.py        # Dataset collection
│   └── download_real_dataset.py        # Additional data sources
├── data/
│   └── CPED-7/                         # Dataset (74 sample images included)
│       ├── train/
│       ├── val/
│       ├── test/
│       └── dataset_info.json
├── train.py                            # Training script
├── evaluate.py                         # Evaluation script
├── config.py                           # Configuration parameters
├── requirements.txt                    # Dependencies
├── README.md                           # This file
├── DATA_COLLECTION_GUIDE.md            # Dataset collection instructions
├── DATASET_GUIDE.md                    # Dataset information
└── LICENSE                             # MIT License
```

## Reproducibility

All implementation details follow the manuscript specifications:

- ✅ Multi-scale CNN stem with parallel dilated convolutions
- ✅ Modified ResNet-50 backbone
- ✅ 12-layer Vision Transformer (768-dim, 12 heads)
- ✅ Spatial, channel, and cross-attention mechanisms
- ✅ Focal Loss + Center Loss (λ=0.003)
- ✅ Differential learning rates (CNN: 5e-5, Transformer: 1e-4)
- ✅ Gradient accumulation (effective batch size: 128)
- ✅ Cosine annealing with warm restarts (T_0=30)
- ✅ Stochastic depth (drop path rate: 0.2)
- ✅ Label smoothing (ε=0.1)
- ✅ Data augmentation (flip, rotation, color jitter)

## Citation

If you use this code or the CPED-7 dataset in your research, please cite:

```bibtex
@article{han2024attention,
  title={An Improved Attention Guided Convolutional Neural Network and Transformer Hybrid Model for Emotion Classification in Traditional Chinese Paintings},
  author={Han, Xiao},
  journal={[Journal Name]},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Sample images: Metropolitan Museum of Art (Open Access)
- Pre-trained weights: ImageNet (ResNet-50)
- All sample images are in the public domain

## Contact

For questions about the code or to request access to the full CPED-7 dataset:

- **Email**: auha368@163.com
- **Institution**: School of Advanced Imaging Science and Film, Chung-Ang University

Please include your institutional affiliation and research purpose when requesting dataset access.

---

**Note**: This repository provides the complete implementation as described in the manuscript. The sample dataset (74 images) is sufficient for code testing and validation. The full CPED-7 dataset (7,842 images) is available upon request for academic research purposes.
