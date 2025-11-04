import torch
import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
import os

class SkinCancerDataset(Dataset):
    def __init__(self, processed_csv_path, image_dir, transform=None):
        """
        Args:
            processed_csv_path (string): Path to the final processed CSV with all data.
            image_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on an image.
        """
        self.data_frame = pd.read_csv(processed_csv_path)
        self.image_dir = image_dir
        self.transform = transform

        # Identify tabular feature columns (exclude image_id and target)
        self.tabular_feature_columns = [
            col for col in self.data_frame.columns if col not in ['image_id', 'target']
        ]

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 1. Get row
        row = self.data_frame.iloc[idx]

        # 2. Image ID and label
        image_id = row['image_id']
        label = torch.tensor(row['target'], dtype=torch.long)

        # 3. Image path (check both .jpg and .png)
        image_path = os.path.join(self.image_dir, f"{image_id}.jpg")
        if not os.path.exists(image_path):
            image_path = os.path.join(self.image_dir, f"{image_id}.png")
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_id} in {self.image_dir}")

        # 4. Load image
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
            "image_id": image_id
        }

