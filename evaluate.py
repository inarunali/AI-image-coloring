"""
Evaluation Script.

This script picks a random image from the Validation Set and visualizes the model's performance.
It displays:
1. Input Image (Grayscale L-channel).
2. AI Prediction (L + Predicted ab).
3. Ground Truth (Original Image).
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import lab2rgb
import random

from src.model import UNet
from src.dataset import ColorizationDataset

# settings
IMAGE_SIZE = 256
# checking for silicon mac (mps)
if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

CHECKPOINT_PATH = "checkpoints/unet_best.pth"


def tensor_to_lab(L, ab):
    """
        Denormalizes tensor data back to LAB numpy array.
        L: [0, 1] -> [0, 100]
        ab: [0, 1] -> [-128, 127]
    """

    # L: [0, 1] -> [0, 100]
    L = L.cpu().numpy() * 100.0

    # ab: [0, 1] -> [-128, 127]
    ab = ab.cpu().numpy() * 255.0 - 128.0

    # combine channels
    lab_image = np.concatenate([L, ab], axis=0)  # shape (3, 256, 256)
    lab_image = lab_image.transpose(1, 2, 0)  # shape (256, 256, 3)

    return lab_image


def visualize_results():
    # load model
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()  # set to evaluation mode

    # load validation data
    val_dataset = ColorizationDataset("data", split="val", size=IMAGE_SIZE)

    # pick a random index
    idx = random.randint(0, len(val_dataset) - 1)
    L_tensor, ab_tensor_true = val_dataset[idx]

    # prepare input for model (add batch dimension)
    # shape: (1, 1, 256, 256)
    L_input = L_tensor.unsqueeze(0).to(DEVICE)

    # predict
    with torch.no_grad():
        ab_predicted = model(L_input)

    # remove batch dimension
    L_tensor = L_tensor  # (1, 256, 256)
    ab_predicted = ab_predicted.squeeze(0)  # (2, 256, 256)

    # convert back to rgb for display

    # grayscale (L + zeros for ab)
    zeros = torch.zeros_like(ab_predicted).cpu()
    img_gray_lab = tensor_to_lab(L_tensor, zeros)
    img_gray = lab2rgb(img_gray_lab)

    # prediction (L + predicted ab)
    img_pred_lab = tensor_to_lab(L_tensor, ab_predicted)
    img_pred = lab2rgb(img_pred_lab)

    # real (L + true ab)
    img_real_lab = tensor_to_lab(L_tensor, ab_tensor_true)
    img_real = lab2rgb(img_real_lab)

    # visualization
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(L_tensor.cpu().squeeze().numpy(), cmap='gray')
    plt.title("Input (Black & White)")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(img_pred)
    plt.title("AI Colorization")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(img_real)
    plt.title("Ground Truth (Real)")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    visualize_results()