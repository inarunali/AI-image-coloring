"""
Custom Dataset Loader for Colorization.

This module handles:
1. Loading images from directories.
2. Converting RGB images to CIELAB color space.
3. Normalizing channels:
   - L channel: scaled to [0, 1]
   - ab channels: shifted and scaled to [0, 1] (from original [-128, 127])
4. Returning PyTorch tensors.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
from skimage.color import rgb2lab
import numpy as np
import torchvision.transforms as T
import glob
import os


class ColorizationDataset(Dataset):
    def __init__(self, root_dir, split="train", size=256):
        # settings
        self.root_dir = root_dir
        self.split = split
        self.size = size
        self.files_dir = os.path.join(root_dir, split)

        # loading file paths
        self.image_paths = glob.glob(os.path.join(self.files_dir, "*"))

        # resizing images
        self.transforms = T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")

        # resizing n converting to numpy array
        img = self.transforms(img)
        img = np.array(img)

        # converting rgb to lab
        # l is [0, 100], a and b are [-128, 127]
        img_lab = rgb2lab(img).astype("float32")

        # normalizing
        # l channel: [0, 100] -> [0, 1]
        L = img_lab[:, :, 0] / 100.0

        # ab channels: [-128, 127] -> [0, 1]
        ab = img_lab[:, :, 1:]
        ab = (ab + 128.0) / 255.0

        # converting to tensor (c, h, w)
        L_tensor = torch.from_numpy(L).unsqueeze(0)
        ab_tensor = torch.from_numpy(ab.transpose((2, 0, 1)))

        return L_tensor, ab_tensor