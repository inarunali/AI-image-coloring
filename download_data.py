"""
Script for downloading and preparing the Oxford 102 Flowers dataset.

This script:
1. Downloads the dataset archive from the official Oxford URL.
2. Extracts the raw images.
3. Splits the data into Train (80%), Validation (10%), and Test (10%) sets.
4. Organizes images into respective directories.
"""

import requests
import tarfile
import shutil
from pathlib import Path
import random

# settings
# Oxford 102 flowers dataset
URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
BASE_DIR = Path(".").resolve()
DATA_DIR = BASE_DIR / "data"

# defining directories
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"


def make_dirs():
    # creating directories if they don't exist
    dirs = [DATA_DIR, RAW_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("directories created")


def download_file(url, save_path):
    if save_path.exists():
        print("file already exists, skipping download.")
        return

    print(f"downloading data from: {url}")
    try:
        r = requests.get(url, stream=True)

        # download tracking
        with open(save_path, 'wb') as f:
            downloaded_size = 0
            chunk_size = 1024 * 1024

            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded_size += len(chunk)

                    current_mb = downloaded_size // (1024 * 1024)
                    if current_mb % 10 == 0:
                        print(f"Downloaded: {current_mb} MB...")
    except Exception as e:
        print(f"error downloading: {e}")


def prepare_data(archive_path):
    try:
        with tarfile.open(archive_path, 'r:gz') as z:
            z.extractall(RAW_DIR)
    except Exception as e:
        print(f"error extracting archive: {e}")
        return

    # finding all jpg
    images = list(RAW_DIR.rglob("*.jpg"))

    if not images:
        print("error - raw folder is empty.")
        return

    print(f"found {len(images)} images")

    # shuffling list to ensure random split
    random.shuffle(images)

    # split ratios: 80% train, 10% val, 10% test
    n = len(images)
    train_end = int(n * 0.8)
    val_end = train_end + int(n * 0.1)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    # function for moving files
    def move_list(file_list, target_dir):
        for f in file_list:
            shutil.move(str(f), str(target_dir / f.name))

    # move files to respective folders
    move_list(train_imgs, TRAIN_DIR)
    move_list(val_imgs, VAL_DIR)
    move_list(test_imgs, TEST_DIR)

    shutil.rmtree(RAW_DIR)

    print("data preparation complete")
    print(f"Train set: {len(train_imgs)}")
    print(f"Val set:   {len(val_imgs)}")
    print(f"Test set:  {len(test_imgs)}")


if __name__ == "__main__":
    make_dirs()
    archive_file = DATA_DIR / "images.tgz"

    download_file(URL, archive_file)

    # extract and split if train dir is empty
    if not list(TRAIN_DIR.glob("*")):
        prepare_data(archive_file)
    else:
        print("data is already prepared.")