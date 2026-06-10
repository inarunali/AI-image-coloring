
"""
Model Download Script.

This script is used to download the pre-trained U-Net model weights.
It checks if the model file already exists in the 'checkpoints' directory.
If not, it downloads the file from a specified URL (e.g., cloud storage).
"""

import requests
from pathlib import Path

# settings
MODEL_URL = "https://drive.google.com/uc?export=download&id=1YV-UJ3-tLhZvv1Y_IkKwvBquEgexl-ju"

BASE_DIR = Path(".").resolve()
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
MODEL_FILENAME = "unet_best.pth"
MODEL_PATH = CHECKPOINT_DIR / MODEL_FILENAME


def download_file(url, dest_path):
    """Downloads a file from a URL (simple version without progress bar)."""
    try:
        print(f"downloading model from provided URL")

        response = requests.get(url, stream=True)
        response.raise_for_status()  # checking for http errors

        # Save the file
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print("Download complete")

    except Exception as e:
        print(f"Error downloading model: {e}")

if __name__ == "__main__":
    # creating checkpoints directory if it doesn't exist
    if not CHECKPOINT_DIR.exists():
        print(f"Creating directory: {CHECKPOINT_DIR}")
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # checking if model is already there
    if MODEL_PATH.exists():
        print(f"Model already exists at: {MODEL_PATH}")
        print("Skipping download.")
    else:
        print(f"Model not found at {MODEL_PATH}")
        download_file(MODEL_URL, MODEL_PATH)