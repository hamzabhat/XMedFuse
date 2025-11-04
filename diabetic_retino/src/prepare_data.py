import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from multiprocess import freeze_support  # Import freeze_support

# --- Configuration (Constants are fine at the top level) ---
PATIENT_SUBSET_FRAC = 0.25
VALIDATION_SET_SIZE = 0.2
IMAGE_SAVE_DIR = '../data/oct_images/'
OUTPUT_TRAIN_CSV = '../data/train_dataset.csv'
OUTPUT_VAL_CSV = '../data/validation_dataset.csv'
OUTPUT_SCALER = '../outputs/scaler.joblib'


def main():
    """All script logic is now inside this function."""

    # Create output directories if they don't exist
    os.makedirs(IMAGE_SAVE_DIR, exist_ok=True)
    os.makedirs('../outputs', exist_ok=True)

    # --- 1. Load Full Dataset (Metadata Only) ---
    print("Loading full OLIVES dataset...")
    olives = load_dataset('gOLIVES/OLIVES_Dataset', 'disease_classification', split='train')

    print("Fetching metadata for patient-level subsetting (this is fast)...")
    metadata_df = olives.select_columns(["Patient_ID", "Disease Label"]).to_pandas()
    print(f"Full dataset has {len(metadata_df)} images from {metadata_df['Patient_ID'].nunique()} patients.")

    # --- 2. Create a Patient-Level Stratified Subset ---
    patient_df = metadata_df.drop_duplicates(subset=['Patient_ID'])
    patient_labels = patient_df[['Patient_ID', 'Disease Label']]

    print(f"Creating a {PATIENT_SUBSET_FRAC * 100}% stratified subset of *patients*...")
    _, subset_patients_df = train_test_split(
        patient_labels,
        test_size=PATIENT_SUBSET_FRAC,
        random_state=42,
        stratify=patient_labels['Disease Label']
    )
    chosen_patient_ids = set(subset_patients_df['Patient_ID'])
    print(f"Selected {len(chosen_patient_ids)} patients for the subset.")

    # --- 3. Filter the HF Dataset (Optimized) ---
    print("Filtering the full Hugging Face dataset (this may take a moment)...")
    subset_dataset = olives.filter(
        lambda example: example['Patient_ID'] in chosen_patient_ids,
        num_proc=4  # Use multiple cores to speed up filtering
    )
    print(f"Subset created with {len(subset_dataset)} total images.")

    # --- 4. Save Images to Disk and Build Final DataFrame ---
    data_list = []
    print(f"Saving {len(subset_dataset)} images to {IMAGE_SAVE_DIR}...")
    for i, sample in enumerate(tqdm(subset_dataset, total=len(subset_dataset))):
        image = sample['Image']
        image_id = f"oct_scan_{i}.png"
        image_path = os.path.join(IMAGE_SAVE_DIR, image_id)
        image.save(image_path)

        data_list.append({
            'image_id': image_id,
            'BCVA': sample['BCVA'],
            'CST': sample['CST'],
            'Patient_ID': sample['Patient_ID'],
            'target': sample['Disease Label']
        })

    df_processed = pd.DataFrame(data_list)
    print("Image saving complete.")

    # --- 5. Handle Missing Tabular Data ---
    print("Processing tabular data and handling missing values...")
    df_processed['BCVA'] = pd.to_numeric(df_processed['BCVA'], errors='coerce')
    df_processed['CST'] = pd.to_numeric(df_processed['CST'], errors='coerce')

    bcva_mean = df_processed['BCVA'].mean()
    cst_mean = df_processed['CST'].mean()
    df_processed['BCVA'].fillna(bcva_mean, inplace=True)
    df_processed['CST'].fillna(cst_mean, inplace=True)

    # --- 6. Scale Numerical Features ---
    tabular_features = ['BCVA', 'CST']
    scaler = StandardScaler()

    print(f"Applying StandardScaler to: {tabular_features}")
    df_processed[tabular_features] = scaler.fit_transform(df_processed[tabular_features])
    print("Scaling complete.")

    # --- 7. Perform Patient-Level Train/Validation Split ---
    print("Performing patient-level train/validation split...")
    unique_patients = df_processed.drop_duplicates(subset=['Patient_ID'])
    patient_id_list = unique_patients['Patient_ID']
    patient_targets = unique_patients['target']

    train_patient_ids, val_patient_ids = train_test_split(
        patient_id_list,
        test_size=VALIDATION_SET_SIZE,
        random_state=42,
        stratify=patient_targets
    )

    train_df = df_processed[df_processed['Patient_ID'].isin(train_patient_ids)].copy()
    val_df = df_processed[df_processed['Patient_ID'].isin(val_patient_ids)].copy()

    print(f"Train set: {len(train_df)} images from {len(train_patient_ids)} patients.")
    print(f"Validation set: {len(val_df)} images from {len(val_patient_ids)} patients.")

    # --- 8. Verify Class Balance ---
    print("\nVerifying class balance (stratification):")
    print("Train Set Distribution:\n", train_df['target'].value_counts(normalize=True))
    print("\nValidation Set Distribution:\n", val_df['target'].value_counts(normalize=True))

    # --- 9. Save Final Artifacts ---
    print(f"\nSaving train data to {OUTPUT_TRAIN_CSV}")
    train_df.to_csv(OUTPUT_TRAIN_CSV, index=False)

    print(f"Saving validation data to {OUTPUT_VAL_CSV}")
    val_df.to_csv(OUTPUT_VAL_CSV, index=False)

    print(f"Saving fitted scaler to {OUTPUT_SCALER}")
    joblib.dump(scaler, OUTPUT_SCALER)

    print("\n✅ Data preparation complete!")


# --- This is the fix ---
if __name__ == '__main__':
    # This line is required for Windows multiprocessing to work correctly
    freeze_support()

    # Run the main data preparation logic
    main()