import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import os
from tqdm import tqdm
import time
import numpy as np

# Import all our custom modules
import config
from dataset import OCTDataset  # --- CHANGED: Using our new dataset class ---
from model import MultiModalFramework


def run_one_epoch(is_training, model, dataloader, optimizer, criterion, device):
    """
    Handles a single epoch for either training or validation.
    """
    model.train() if is_training else model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    description = "Training" if is_training else "Validation"
    progress_bar = tqdm(dataloader, desc=description, unit="batch")

    for batch in progress_bar:
        images = batch["image"].to(device)
        tabular = batch["tabular"].to(device)
        labels = batch["label"].to(device)
        model_batch = {"image": images, "tabular": tabular}

        with torch.set_grad_enabled(is_training):
            outputs = model(model_batch)
            main_loss = criterion(outputs["logits"], labels)
            reg_loss = outputs["reg_loss"]
            total_loss = main_loss + reg_loss

            if is_training:
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

        running_loss += total_loss.item()
        preds = torch.argmax(outputs["logits"], dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        progress_bar.set_postfix(loss=total_loss.item())

    avg_loss = running_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    # --- CHANGED: Use 'binary' averaging for a 2-class problem ---
    f1 = f1_score(all_labels, all_preds, average="binary")

    return avg_loss, accuracy, f1


def run_training():
    """The main function to set up and run the entire training process."""
    print(f"Using device: {config.DEVICE}")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # --- 1. Data Preparation with Full Transforms ---
    # These transforms are excellent and reusable for OCT scans
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # --- 2. Load Pre-Split, Patient-Safe Datasets ---
    # --- THIS SECTION IS NOW SIMPLIFIED ---

    # Load the training dataset
    train_dataset = OCTDataset(
        processed_csv_path=config.TRAIN_CSV,
        image_dir=config.IMAGE_DIR,
        transform=train_transforms
    )

    # Load the validation dataset
    val_dataset = OCTDataset(
        processed_csv_path=config.VAL_CSV,
        image_dir=config.IMAGE_DIR,
        transform=val_transforms
    )

    # ⭐ Dynamically get tabular dimension from the dataset (still works!)
    tabular_input_dim = len(train_dataset.tabular_feature_columns)
    print(f"Detected {tabular_input_dim} tabular features (from config: {config.TABULAR_INPUT_DIM}).")

    # Verify the config matches the data
    if tabular_input_dim != config.TABULAR_INPUT_DIM:
        raise ValueError(
            f"Config mismatch! config.py expects {config.TABULAR_INPUT_DIM} features, but dataset has {tabular_input_dim}.")

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)

    # --- 3. Model, Optimizer, and Loss Function ---
    model = MultiModalFramework(
        tabular_input_dim=config.TABULAR_INPUT_DIM,  # We use the verified config value
        num_classes=config.NUM_CLASSES,
        cnn_model_name=config.MODEL_NAME,
        fusion=config.FUSION_TYPE
    ).to(config.DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    # --- 4. The Training Loop ---
    best_val_f1 = 0.0
    start_time = time.time()

    print("Starting training for Diabetic Retinopathy (DR vs. DME)...")
    for epoch in range(config.EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{config.EPOCHS} ---")

        train_loss, train_acc, train_f1 = run_one_epoch(True, model, train_loader, optimizer, criterion, config.DEVICE)
        val_loss, val_acc, val_f1 = run_one_epoch(False, model, val_loader, optimizer, criterion, config.DEVICE)

        print(f"Train -> Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1 (binary): {train_f1:.4f}")
        print(f"Valid -> Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1 (binary): {val_f1:.4f}")

        # Save the model if it has the best validation F1-score so far
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_path = os.path.join(config.OUTPUT_DIR, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"✅ New best model saved to {save_path} with F1-score: {best_val_f1:.4f}")

    end_time = time.time()
    print(f"\nTraining complete in {(end_time - start_time) / 60:.2f} minutes.")
    print(f"Best validation F1-score achieved: {best_val_f1:.4f}")


if __name__ == "__main__":
    # Add freeze_support() for Windows multiprocessing compatibility
    from multiprocess import freeze_support

    freeze_support()

    run_training()