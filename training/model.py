import torch
import torch.nn as nn


class UNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=44):
        super().__init__()
        self.enc1 = self._double_conv(in_channels, 16)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = self._double_conv(16, 32)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = self._double_conv(32, 64)
        self.pool3 = nn.MaxPool3d(2)
        self.enc4 = self._double_conv(64, 128)
        self.pool4 = nn.MaxPool3d(2)

        self.bottleneck = self._double_conv(128, 256)

        self.up4 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec4 = self._double_conv(256, 128)
        self.up3 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec3 = self._double_conv(128, 64)
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self._double_conv(64, 32)
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = self._double_conv(32, 16)

        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)

    def _double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool1(x1))
        x3 = self.enc3(self.pool2(x2))
        x4 = self.enc4(self.pool3(x3))
        x5 = self.bottleneck(self.pool4(x4))

        x = self.up4(x5)
        x = torch.cat([x4, x], dim=1)
        x = self.dec4(x)
        x = self.up3(x)
        x = torch.cat([x3, x], dim=1)
        x = self.dec3(x)
        x = self.up2(x)
        x = torch.cat([x2, x], dim=1)
        x = self.dec2(x)
        x = self.up1(x)
        x = torch.cat([x1, x], dim=1)
        x = self.dec1(x)

        out = self.out_conv(x)
        return out


def get_fdi_label_map():
    RAW_TO_CONTIGUOUS = {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
        11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18,
        40: 19,
        21: 20, 22: 21, 23: 22, 24: 23, 25: 24, 26: 25, 27: 26, 28: 27,
        31: 28, 32: 29, 33: 30, 34: 31, 35: 32, 36: 33, 37: 34, 38: 35,
        41: 36, 42: 37, 43: 38, 44: 39, 45: 40, 46: 41, 47: 42, 48: 43
    }
    return {v: k for k, v in RAW_TO_CONTIGUOUS.items() if v != 0}
