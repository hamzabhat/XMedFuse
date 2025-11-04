import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import os

class OCTDataset(Dataset):
    def __init__(self, processed_csv_path, image_dir, transform=None):
        """
        Args:
            processed_csv_path (string): Path to the final processed CSV (e.g., train_dataset.csv).
            image_dir (string): Directory with all the OCT images.
            transform (callable, optional): Optional transform to be applied on an image.
        """
        self.data_frame = pd.read_csv(processed_csv_path)
        self.image_dir = image_dir
        self.transform = transform

        # Updated: Identify tabular feature columns (exclude Patient_ID as well)
        self.tabular_feature_columns = [
            col for col in self.data_frame.columns if col not in ['image_id', 'target', 'Patient_ID']
        ]

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 1. Get row
        row = self.data_frame.iloc[idx]

        # 2. Image ID and label
        image_id = row['image_id'] # This is now the full filename, e.g., "oct_scan_0.png"
        label = torch.tensor(row['target'], dtype=torch.long)
        patient_id = row['Patient_ID']

        # 3. Image path (Simplified)
        image_path = os.path.join(self.image_dir, image_id)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # 4. Load image
        # OCTs are grayscale, but pre-trained models expect 3 channels (RGB)
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # 5. Tabular features → tensor
        tabular_features = row[self.tabular_feature_columns].to_numpy().astype('float32')
        tabular_features = torch.tensor(tabular_features, dtype=torch.float)

        # 6. Return as dictionary for clarity
        return {
            "image": image,
            "tabular": tabular_features,
            "label": label,
            "image_id": image_id,
            "patient_id": patient_id # Added for better debugging/analysis
        }