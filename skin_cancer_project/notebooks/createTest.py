import os
import shutil
import pandas as pd

# --- Paths ---
DATA_DIR = "../data"
IMG_DIR = os.path.join(DATA_DIR, "HAM10000_images")
META_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
TEST_DIR = os.path.join(DATA_DIR, "test_images")

# --- Diagnosis mapping ---
CLASS_MAP = {
    "nv": "Non-cancerous_lesion",
    "akiec": "Actinic_Keratosis",
    "bcc": "Basal_Cell_Carcinoma",
    "mel": "Melanoma"
}

# --- Create test folder ---
os.makedirs(TEST_DIR, exist_ok=True)

# --- Read metadata ---
df = pd.read_csv(META_PATH)

# --- Filter only the 4 classes we care about ---
df = df[df["dx"].isin(CLASS_MAP.keys())]

# --- For each class, pick up to 5 samples ---
for dx_code, dx_name in CLASS_MAP.items():
    subset = df[df["dx"] == dx_code]
    sample_df = subset.sample(n=min(5, len(subset)), random_state=42)

    # Make a subfolder for each disease
    class_dir = os.path.join(TEST_DIR, dx_name)
    os.makedirs(class_dir, exist_ok=True)

    for _, row in sample_df.iterrows():
        image_id = row["image_id"] + ".jpg"
        src_path = os.path.join(IMG_DIR, image_id)

        age = str(row["age"]) if not pd.isna(row["age"]) else "unknownAge"
        sex = str(row["sex"]) if not pd.isna(row["sex"]) else "unknownSex"
        loc = str(row["localization"]) if not pd.isna(row["localization"]) else "unknownLoc"

        new_name = f"{dx_name}_{age}_{sex}_{loc}_{row['image_id']}.jpg"
        dst_path = os.path.join(class_dir, new_name)

        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)

print(f"✅ Saved test images into {TEST_DIR} (5 per class where available).")
