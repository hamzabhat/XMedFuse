import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import sys, os
import pandas as pd

# Add the 'src' directory (one level up) to the Python path
sys.path.append(os.path.abspath("../src"))

# 1. Import the new dataset class
try:
    from dataset import OCTDataset
except ImportError:
    print("❌ ERROR: Could not import OCTDataset. Make sure 'src/dataset.py' exists at the correct path.")
    sys.exit(1)

# --- Config (from our new config.py) ---
# --- CORRECTED: Paths must go one level up to exit the 'notebooks' folder ---
CSV_PATH = "../data/train_dataset.csv"
IMAGE_DIR = "../data/oct_images/"
EXPECTED_TABULAR_FEATURES = 2 # Should be 2 (BCVA, CST)

print(f"Attempting to load CSV: {CSV_PATH}")
print(f"Attempting to load images from: {IMAGE_DIR}")

# --- Transforms for images (simple version for testing) ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- Load Dataset ---
try:
    dataset = OCTDataset(
        processed_csv_path=CSV_PATH,
        image_dir=IMAGE_DIR,
        transform=transform
    )
    print(f"✅ Successfully loaded dataset with {len(dataset)} samples.")
except Exception as e:
    print(f"❌ Failed to load dataset. Error: {e}")
    print("   Please check your file paths in CSV_PATH and IMAGE_DIR.")
    sys.exit(1)

# --- Wrap in DataLoader for batching ---
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# Get one batch
try:
    batch = next(iter(dataloader))
    print("✅ Successfully fetched one batch from the dataloader.")
except Exception as e:
    print(f"❌ Failed to fetch a batch. Error: {e}")
    sys.exit(1)

# Unpack dictionary
images = batch["image"]
tabular_features = batch["tabular"]
labels = batch["label"]
image_ids = batch["image_id"]
patient_ids = batch["patient_id"] # Check for the new patient_id

# --- Verification ---
print("\n--- ✅ SHAPES CHECK ---")
print(f"Images batch shape: {images.shape}")        # Expect [4, 3, 224, 224]
print(f"Tabular batch shape: {tabular_features.shape}")  # Expect [4, 2]
print(f"Labels batch shape: {labels.shape}")        # Expect [4]

print("\n--- ✅ DATA CHECK ---")
print(f"Sample labels: {labels.tolist()}")        # Expect [0, 1, 1, 0] (or similar)
print(f"Sample Patient IDs: {patient_ids}")
print(f"Sample image_id: {image_ids[0]}")
print(f"Sample tabular row (scaled): {tabular_features[0].tolist()}") # Expect 2 numbers

# --- Final Dimension Check ---
if tabular_features.shape[1] == EXPECTED_TABULAR_FEATURES:
    print(f"\n✅ Tabular feature dimension is correct ({EXPECTED_TABULAR_FEATURES}).")
else:
    print(f"\n❌ ERROR: Tabular feature dimension is WRONG.")
    print(f"   Expected {EXPECTED_TABULAR_FEATURES} features, but got {tabular_features.shape[1]}.")
    print("   Check the `tabular_feature_columns` in `src/dataset.py`.")