import torch

# --- 1. Data and Path Configuration ---
IMAGE_DIR = "data/HAM10000_images/"
PROCESSED_CSV = "data/processed_dataset.csv"
OUTPUT_DIR = "outputs/"

# --- 2. Model Configuration ---
# You can easily switch the CNN backbone here
MODEL_NAME = 'resnet50'  # 'resnet50', 'densenet121', or 'efficientnet_b0'
FUSION_TYPE = 'cross_attention'  # 'cross_attention' or 'concat'
NUM_CLASSES = 4  # As defined in your prepare_data.py script

# This now matches the actual data from your sanity check
TABULAR_INPUT_DIM = 19  # Corrected dimension

# --- 3. Training Hyperparameters ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 25
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5  # A form of regularization to prevent overfitting
