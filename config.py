"""
Configuration file for Chinese Painting Emotion Classification
Based on the manuscript parameters
"""

# Dataset Configuration
DATASET_NAME = "CPED-7"
NUM_CLASSES = 7
EMOTION_CATEGORIES = [
    'tranquility',  # 2,145 samples (27.4%)
    'melancholy',   # 1,234 samples (15.7%)
    'vigor',        # 987 samples (12.6%)
    'elegance',     # 1,456 samples (18.6%)
    'desolation',   # 756 samples (9.6%)
    'joy',          # 892 samples (11.4%)
    'solemnity'     # 372 samples (4.7%)
]

# Dataset distribution (from Table 1)
CLASS_DISTRIBUTION = {
    'tranquility': 2145,
    'melancholy': 1234,
    'vigor': 987,
    'elegance': 1456,
    'desolation': 756,
    'joy': 892,
    'solemnity': 372
}

TOTAL_SAMPLES = 7842

# Image preprocessing
IMAGE_SIZE = 448  # 448x448 pixels
PATCH_SIZE = 16   # 16x16 patches for ViT
NUM_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2  # 784 patches

# Data augmentation (from manuscript)
AUGMENTATION = {
    'horizontal_flip_prob': 0.5,
    'rotation_range': 15,  # degrees
    'brightness_range': (0.8, 1.2),
    'contrast_range': (0.8, 1.2)
}

# Model Architecture
MODEL_NAME = "AttentionGuidedCNNTransformer"

# CNN Backbone (ResNet-based)
CNN_BACKBONE = "resnet50"  # Can be resnet50 or resnet101
CNN_PRETRAINED = True  # ImageNet pre-trained weights

# Transformer Configuration
TRANSFORMER_DIM = 768
TRANSFORMER_DEPTH = 12
TRANSFORMER_HEADS = 12
TRANSFORMER_MLP_DIM = 3072
TRANSFORMER_DROPOUT = 0.1

# Regularization (from manuscript)
DROPOUT_TRANSFORMER = 0.1  # Dropout in transformer blocks
DROPOUT_CLASSIFIER = 0.3  # Dropout in classification head
STOCHASTIC_DEPTH_PROB = 0.8  # Target survival probability
LABEL_SMOOTHING = 0.1  # Label smoothing epsilon
GRADIENT_CLIP_NORM = 1.0  # Gradient clipping max norm

# Attention Modules
ATTENTION_TYPES = ['spatial', 'channel', 'cross']
SPATIAL_ATTENTION_REDUCTION = 16
CHANNEL_ATTENTION_REDUCTION = 16

# Training Configuration
BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch size = 128
LEARNING_RATE_TRANSFORMER = 1e-4  # For transformer branch
LEARNING_RATE_CNN = 5e-5  # For pre-trained CNN backbone
WEIGHT_DECAY = 0.05  # As specified in manuscript
NUM_EPOCHS = 200  # As specified in manuscript
WARMUP_EPOCHS = 0  # Not used in manuscript

# Optimizer
OPTIMIZER = "AdamW"
BETAS = (0.9, 0.999)
EPSILON = 1e-8

# Learning Rate Scheduler (Cosine Annealing with Warm Restarts)
LR_SCHEDULER = "cosine_warm_restarts"
T_0 = 30  # Restart every 30 epochs
T_MULT = 1
ETA_MIN = 1e-6
LR_RESTART_FACTOR = 0.85  # Multiply by 0.85 after each restart

# Loss Function (Focal Loss + Center Loss as in manuscript)
LOSS_FUNCTION = "focal_center"
FOCAL_ALPHA = 1.0
FOCAL_GAMMA = 2.0
CENTER_LOSS_WEIGHT = 0.003  # Lambda in manuscript
CENTER_LOSS_LR = 0.5  # Learning rate for center updates

# Data Split
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Early Stopping (from manuscript)
EARLY_STOPPING_PATIENCE = 20  # Stop if no improvement for 20 epochs
EARLY_STOPPING_METRIC = "val_loss"  # Based on validation loss

# Mixed Precision Training (from manuscript)
USE_AMP = True  # Automatic mixed precision

# Hardware
DEVICE = "cuda"  # or "cpu"
NUM_WORKERS = 4
PIN_MEMORY = True

# Evaluation Metrics
METRICS = ['accuracy', 'weighted_accuracy', 'precision', 'recall', 'f1_score']

# Model Checkpointing
SAVE_BEST_MODEL = True
CHECKPOINT_DIR = "checkpoints"
SAVE_FREQUENCY = 5  # Save every 5 epochs

# Logging
LOG_DIR = "logs"
LOG_FREQUENCY = 10  # Log every 10 batches

# Visualization
VISUALIZE_ATTENTION = True
ATTENTION_SAVE_DIR = "results/attention_maps"

# Expected Performance (from manuscript Table 3)
EXPECTED_ACCURACY = 0.914  # 91.4%
EXPECTED_PRECISION = 0.911  # 91.1%
EXPECTED_RECALL = 0.908  # 90.8%
EXPECTED_F1 = 0.909  # 90.9%

# Baseline Comparisons (from manuscript Table 3)
BASELINES = {
    'ResNet-50': 0.823,
    'ResNet-101': 0.841,
    'EfficientNet-B4': 0.852,
    'ViT-B/16': 0.868,
    'Swin-T': 0.859,
    'DeiT-B': 0.871,
    'ConvNeXt-T': 0.865,
    'CvT-13': 0.854
}

# Random Seed
RANDOM_SEED = 42
