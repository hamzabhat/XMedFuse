import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import sys, os
sys.path.append(os.path.abspath(".."))  # add project root to path

from src.dataset import SkinCancerDataset

# --- Config ---
CSV_PATH = "../data/processed_dataset.csv"
IMAGE_DIR = "../data/HAM10000_images"

# --- Transforms for images ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # match model input size
    transforms.ToTensor(),
])

# --- Load Dataset ---
dataset = SkinCancerDataset(
    processed_csv_path=CSV_PATH,
    image_dir=IMAGE_DIR,
    transform=transform
)

# --- Wrap in DataLoader for batching ---
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)


# Get one batch
batch = next(iter(dataloader))

# Unpack dictionary
images = batch["image"]
tabular_features = batch["tabular"]
labels = batch["label"]
image_ids = batch["image_id"]


print("✅ Shapes check:")
print(f"Images batch: {images.shape}")        # Expect [4, 3, 224, 224]
print(f"Tabular batch: {tabular_features.shape}")  # Expect [4, num_tab_features]
print(f"Labels batch: {labels.shape}")        # Expect [4]

print("\nSample labels:", labels.tolist())
print("Sample tabular row:", tabular_features[0])
