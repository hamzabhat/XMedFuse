import torch

# --- 1. Data and Path Configuration ---
IMAGE_DIR = "data/oct_images/"
# We now have separate, pre-split files from our prepare_data.py script
TRAIN_CSV = "data/train_dataset.csv"
VAL_CSV = "data/validation_dataset.csv"
OUTPUT_DIR = "outputs/"

# --- 2. Model Configuration ---
MODEL_NAME = 'efficientnet_b0'  # 'resnet50', 'densenet121', or 'efficientnet_b0'
FUSION_TYPE = 'cross_attention'  # 'cross_attention' or 'concat'
NUM_CLASSES = 2  # Updated: 0 (DR) or 1 (DME)

# This now matches our new data: ['BCVA', 'CST']
TABULAR_INPUT_DIM = 2  # Updated: 2 features

# --- 3. Training Hyperparameters ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 25
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5  # A form of regularization to prevent overfitting