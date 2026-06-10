"""
U-Net Architecture Implementation.

This module defines the neural network architecture used for image colorization.
It is a Fully Convolutional Network (FCN) based on U-Net, consisting of:
- Encoder (Downsampling path): Extracts semantic features using Conv2d and MaxPool.
- Bottleneck: Processes the most abstract features.
- Decoder (Upsampling path): Reconstructs spatial resolution using Bilinear Upsampling.
- Skip Connections: Concatenates encoder features with decoder features to preserve details.
"""

import torch
import torch.nn as nn


class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # encoder
        # separate conv blocks from pooling to keep dimensions correct for skip connections

        # block 1 (input: 256x256)
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2, 2)  # 256 -> 128

        # block 2 (input: 128x128)
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2, 2)  # 128 -> 64

        # block 3 (input: 64x64)
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.pool3 = nn.MaxPool2d(2, 2)  # 64 -> 32

        # bottleneck (input: 32x32)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )

        # decoder
        # up 1 (32 to 64)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = nn.Sequential(
            nn.Conv2d(256 + 256, 128, 3, padding=1),  # 256 from bottleneck + 256 from enc3
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        # up 2 (64 to 128)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128 + 128, 64, 3, padding=1),  # 128 from dec1 + 128 from enc2
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # up 3 (128 to 256)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, 3, padding=1),  # 64 from dec2 + 64 from enc1
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # final output: 64 into 2 channels
        self.final = nn.Conv2d(64, 2, 3, padding=1)

    def forward(self, x):
        # encoder
        x1 = self.enc1(x)  # size 256, channels 64 (save for skip)
        p1 = self.pool1(x1)  # size 128

        x2 = self.enc2(p1)  # size 128, channels 128 (save for skip)
        p2 = self.pool2(x2)  # size 64

        x3 = self.enc3(p2)  # size 64, channels 256 (save for skip)
        p3 = self.pool3(x3)  # size 32

        # bottleneck: size 32, channels 256
        b = self.bottleneck(p3)

        # decoder
        # 32 to 64
        up1 = self.up1(b)

        cat1 = torch.cat((up1, x3), dim=1)
        d1 = self.dec1(cat1)

        # 64 to 128
        up2 = self.up2(d1)
        cat2 = torch.cat((up2, x2), dim=1)
        d2 = self.dec2(cat2)

        # 128 to 256
        up3 = self.up3(d2)
        cat3 = torch.cat((up3, x1), dim=1)
        d3 = self.dec3(cat3)

        out = self.final(d3)
        return out