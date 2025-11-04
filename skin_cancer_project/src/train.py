import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import os
from tqdm import tqdm
import time
import numpy as np

# Import all our custom modules
import config
from dataset import SkinCancerDataset
from model import MultiModalFramework


def run_one_epoch(is_training, model, dataloader, optimizer, criterion, device):
    """
    Handles a single epoch for either training or validation.

    Args:
        is_training (bool): If True, runs in training mode. Otherwise, in validation mode.
        model (nn.Module): The neural network model.
        dataloader (DataLoader): The data loader for the current epoch.
        optimizer (torch.optim.Optimizer): The optimizer for training.
        criterion (nn.Module): The loss function.
        device (torch.device): The device to run on (GPU or CPU).

    Returns:
        A tuple of (average_loss, accuracy, f1_score).
    """
    # Set model mode
    model.train() if is_training else model.eval()

    running_loss = 0.0
    all_preds = []
    all_labels = []

    description = "Training" if is_training else "Validation"
    progress_bar = tqdm(dataloader, desc=description, unit="batch")

    for batch in progress_bar:
        # Move data to the selected device
        images = batch["image"].to(device)
        tabular = batch["tabular"].to(device)
        labels = batch["label"].to(device)
        model_batch = {"image": images, "tabular": tabular}

        # The core logic for forward pass, loss calculation, and backpropagation
        with torch.set_grad_enabled(is_training):
            outputs = model(model_batch)
            main_loss = criterion(outputs["logits"], labels)
            reg_loss = outputs["reg_loss"]
            total_loss = main_loss + reg_loss

            if is_training:
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

        # Accumulate loss and predictions for metric calculation
        running_loss += total_loss.item()
        preds = torch.argmax(outputs["logits"], dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # Update progress bar
        progress_bar.set_postfix(loss=total_loss.item())

    avg_loss = running_loss / len(dataloader)
    # Calculate epoch-level metrics using sklearn for robustness
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, accuracy, f1


def run_training():
    """The main function to set up and run the entire training process."""
    print(f"Using device: {config.DEVICE}")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # --- 1. Data Preparation with Full Transforms ---
    # ⭐ INTEGRATED: Full, necessary transforms for training and validation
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

    # --- 2. Dynamic Input Dimension & Stratified Split ---
    full_dataset = SkinCancerDataset(
        processed_csv_path=config.PROCESSED_CSV,
        image_dir=config.IMAGE_DIR,
        transform=None  # No transform needed yet, just for setup
    )

    # ⭐ INTEGRATED: Dynamically get tabular dimension from the dataset
    tabular_input_dim = len(full_dataset.tabular_feature_columns)
    print(f"Detected {tabular_input_dim} tabular features.")

    # Get indices for stratified splitting
    targets = full_dataset.data_frame['target'].values
    train_indices, val_indices = train_test_split(
        np.arange(len(targets)),
        test_size=0.2,
        random_state=42,
        stratify=targets
    )

    # Create the actual datasets with the correct transforms
    train_dataset = SkinCancerDataset(config.PROCESSED_CSV, config.IMAGE_DIR, transform=train_transforms)
    val_dataset = SkinCancerDataset(config.PROCESSED_CSV, config.IMAGE_DIR, transform=val_transforms)

    # Use Subset to apply the stratified split without reloading data
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(train_subset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)

    # --- 3. Model, Optimizer, and Loss Function ---
    model = MultiModalFramework(
        tabular_input_dim=tabular_input_dim,  # Using the dynamic dimension
        num_classes=config.NUM_CLASSES,
        cnn_model_name=config.MODEL_NAME,
        fusion=config.FUSION_TYPE
    ).to(config.DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    # --- 4. The Training Loop ---
    best_val_f1 = 0.0
    start_time = time.time()

    print("Starting training...")
    for epoch in range(config.EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{config.EPOCHS} ---")

        train_loss, train_acc, train_f1 = run_one_epoch(True, model, train_loader, optimizer, criterion, config.DEVICE)
        val_loss, val_acc, val_f1 = run_one_epoch(False, model, val_loader, optimizer, criterion, config.DEVICE)

        print(f"Train -> Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
        print(f"Valid -> Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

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
    run_training()
