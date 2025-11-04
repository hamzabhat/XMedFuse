import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import os

# --- Configuration ---
METADATA_PATH = '../data/HAM10000_metadata.csv'
OUTPUT_DATASET_PATH = '../data/processed_dataset.csv'
OUTPUT_SCALER_PATH = '../outputs/scaler.joblib'
OUTPUT_ENCODER_PATH = '../outputs/one_hot_encoder.joblib'

# Create output directories if they don't exist
os.makedirs('../outputs', exist_ok=True)
os.makedirs('../data', exist_ok=True)

# --- 1. Load Data ---
print("Loading metadata...")
df = pd.read_csv(METADATA_PATH)

# --- 2. Handle Missing Values ---
print("Handling missing values...")
mean_age = df['age'].mean()
df['age'].fillna(mean_age, inplace=True)
print(f"Filled missing age values with mean: {mean_age:.2f}")

# --- 3. Define Features ---
categorical_features = ['sex', 'localization']
numerical_features = ['age']
print(f"Categorical features: {categorical_features}")
print(f"Numerical features: {numerical_features}")

# --- 4. Encode Features ---
print("Applying One-Hot Encoding...")
one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_cats = one_hot_encoder.fit_transform(df[categorical_features])
cat_columns = one_hot_encoder.get_feature_names_out(categorical_features)

print("Applying Standardization...")
scaler = StandardScaler()
scaled_nums = scaler.fit_transform(df[numerical_features])

# Combine processed features
processed_tabular_data = np.concatenate([scaled_nums, encoded_cats], axis=1)
all_columns = numerical_features + list(cat_columns)

# --- 5. Encode Targets (4 classes: Non-cancer + 3 cancers) ---
cancer_mapping = {
    'bkl': 0, 'df': 0, 'nv': 0, 'vasc': 0,  # Non-cancer
    'akiec': 1,                             # Cancer type 1
    'bcc': 2,                               # Cancer type 2
    'mel': 3                                # Cancer type 3
}
df['target'] = df['dx'].map(cancer_mapping)

# Print class distribution
print("\nClass distribution after mapping:")
print(df['target'].value_counts())

# --- 6. Merge into Final Dataset ---
processed_df = pd.concat(
    [df[['image_id', 'target']].reset_index(drop=True),
     pd.DataFrame(processed_tabular_data, columns=all_columns)],
    axis=1
)

# Save as single dataset
print(f"\nSaving final processed dataset to {OUTPUT_DATASET_PATH}")
processed_df.to_csv(OUTPUT_DATASET_PATH, index=False)

# Save scaler and encoder
print(f"Saving scaler to {OUTPUT_SCALER_PATH}")
joblib.dump(scaler, OUTPUT_SCALER_PATH)

print(f"Saving one-hot encoder to {OUTPUT_ENCODER_PATH}")
joblib.dump(one_hot_encoder, OUTPUT_ENCODER_PATH)

print("\n✅ Data preparation complete!")
print(f"Final shape of processed dataset: {processed_df.shape}")
print("Target labels encoded as: 0=Non-cancer, 1=akiec, 2=bcc, 3=mel")
