"""
Main Training Script.

This script manages the training process of the U-Net model.
Key steps:
1. Loads the dataset (Train/Val).
2. Initializes the U-Net model, MSE Loss function, and Adam optimizer.
3. Runs the training loop for specified epochs.
4. Validates the model after each epoch.
5. Saves the best model checkpoint based on validation loss.

Hyperparameters:
- Batch Size: 16
- Learning Rate: 0.001
- Epochs: 20
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time

from src.model import UNet
from src.dataset import ColorizationDataset

# settings
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 20
IMAGE_SIZE = 256

# checking for silicon mac (mps) or nvidia (cuda)
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"  # optimal for my machine
else:
    DEVICE = "cpu"

CHECKPOINT_DIR = "checkpoints"
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "unet_best.pth")


def train():
    print(f"device: {DEVICE}")

    # loading data
    print("loading datasets")
    train_dataset = ColorizationDataset("data", split="train", size=IMAGE_SIZE)
    val_dataset = ColorizationDataset("data", split="val", size=IMAGE_SIZE)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # setting up model
    model = UNet().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # creating checkpoint dir
    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)

    best_val_loss = float("inf")

    print("starting training...")

    # training loop
    for epoch in range(EPOCHS):
        start_time = time.time()

        # training phase
        model.train()
        train_loss = 0.0

        for i, (L, ab) in enumerate(train_loader):
            L = L.to(DEVICE)
            ab = ab.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(L)
            loss = criterion(outputs, ab)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # progress tracking
            if i % 100 == 0 and i > 0:
                print(f"   batch {i}/{len(train_loader)} done")

        avg_train_loss = train_loss / len(train_loader)

        # validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for L, ab in val_loader:
                L = L.to(DEVICE)
                ab = ab.to(DEVICE)
                outputs = model(L)
                loss = criterion(outputs, ab)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        end_time = time.time()
        epoch_time = end_time - start_time

        # stats
        print(f"Epoch [{epoch + 1}/{EPOCHS}] "
              f"Time: {epoch_time:.1f}s | "
              f"Train Loss: {avg_train_loss:.5f} | "
              f"Val Loss: {avg_val_loss:.5f}")

        # saving best model
        if avg_val_loss < best_val_loss:
            print(f"   new best model, saving to {BEST_MODEL_PATH}")
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    print("training finished.")


if __name__ == "__main__":
    train()