"""
Inference Script for Custom Images.

This script applies the trained U-Net model to specific images provided by the user
in the 'custom_images' directory. It demonstrates the model's ability to colorize
new, unseen data.

Workflow:
1. Loads a target image defined by INPUT_FILE.
2. Preprocesses the image:
   - Resizes to the model's input size (256x256).
   - Converts RGB to CIELAB color space.
   - Extracts and normalizes the L (Lightness) channel.
3. Loads the pre-trained weights from 'checkpoints/unet_best.pth'. (w raporcie napisalam ze tu miesci sie zmienna nazwy pliku ale jest w 37.linijce..)
4. Generates the 'ab' (color) channels using the network.
5. Reconstructs the RGB image and visualizes the results side-by-side:
   [ Input (Grayscale) | AI Output (Colorized) | Original (Ground Truth) ]

Usage:
    1. Add the image you want to test the model on to custom_images folder or use the default ones
    2. Change the 'INPUT_FILE' variable to your image file name to test different images.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
import torchvision.transforms as T
import sys
import os
from src.model import UNet

# settings
IMAGE_SIZE = 256
CHECKPOINT_PATH = "checkpoints/unet_best.pth"
INPUT_FILE = "magnolia.jpg"  # PASTE THE FILE NAME OF YOUR IMAGE HERE

# checking for silicon mac (mps)
if torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


def process_custom_image(image_path):
    print(f"processing: {image_path}")

    # loading image
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"could not open image: {e}")
        return

    # resizing to model input size
    transform = T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BICUBIC)
    img_resized = transform(img)
    img_np = np.array(img_resized)

    # preparing ground truth (original colors) for comparison
    img_lab = rgb2lab(img_np).astype("float32")
    L_orig = img_lab[:, :, 0]
    ab_orig = img_lab[:, :, 1:]

    # normalizing l channel for model
    L_norm = L_orig / 100.0
    L_tensor = torch.from_numpy(L_norm).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    # running model
    print("running neural network")
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        ab_predicted = model(L_tensor)

    # post-process prediction
    ab_pred = ab_predicted.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    ab_pred = ab_pred * 255.0 - 128.0  # denormalize

    # l + predicted ab
    # original L channel to keep sharpness
    img_pred_lab = np.zeros_like(img_lab)
    img_pred_lab[:, :, 0] = L_orig
    img_pred_lab[:, :, 1:] = ab_pred

    # convert to rgb
    img_pred_rgb = lab2rgb(img_pred_lab)

    # create grayscale version for display
    img_gray_lab = np.zeros_like(img_lab)
    img_gray_lab[:, :, 0] = L_orig
    img_gray_rgb = lab2rgb(img_gray_lab)

    # visualization
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(img_gray_rgb)
    plt.title("Input (Black & White)")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(img_pred_rgb)
    plt.title("AI Colorization")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(img_np)
    plt.title("Original (For Reference)")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    filename = INPUT_FILE

    file_path = os.path.join("custom_images", filename)

    if os.path.exists(file_path):
        process_custom_image(file_path)
    else:
        print(f"error: file {file_path} not found.")
        print("please create 'custom_images' folder and put a jpg file there.")