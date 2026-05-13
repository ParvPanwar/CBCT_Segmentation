import os
import random

import SimpleITK as sitk
import numpy as np
import torch
from torch.utils.data import Dataset


class ToothFairyDataset(Dataset):
    def __init__(self, split_file, data_root, patch_size=64, augment=False):
        self.data_root = data_root
        self.patch_size = patch_size
        self.augment = augment
        self.patient_dirs = []
        with open(split_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                patient_id = line
                self.patient_dirs.append(patient_id)

    def __len__(self):
        return len(self.patient_dirs)

    def __getitem__(self, idx):
        patient_id = self.patient_dirs[idx]
        img_path = os.path.join(self.data_root, "imagesTr", f"{patient_id}_0000.mha")
        mask_path = os.path.join(self.data_root, "labelsTr", f"{patient_id}.mha")

        image = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype(np.float32)
        mask = sitk.GetArrayFromImage(sitk.ReadImage(mask_path)).astype(np.int16)
        
        # Remap labels to 0-43 contiguous
        RAW_TO_CONTIGUOUS = {
            0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
            11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18,
            40: 19,
            21: 20, 22: 21, 23: 22, 24: 23, 25: 24, 26: 25, 27: 26, 28: 27,
            31: 28, 32: 29, 33: 30, 34: 31, 35: 32, 36: 33, 37: 34, 38: 35,
            41: 36, 42: 37, 43: 38, 44: 39, 45: 40, 46: 41, 47: 42, 48: 43
        }
        mapper = np.zeros(50, dtype=np.int16)
        for k, v in RAW_TO_CONTIGUOUS.items():
            mapper[k] = v
        mask = mapper[mask]

        image = self._normalize(image)
        image_patch, mask_patch = self._random_crop(image, mask)

        if self.augment:
            image_patch, mask_patch = self._augment(image_patch, mask_patch)

        image_tensor = torch.from_numpy(image_patch.copy()).float().unsqueeze(0)
        mask_tensor = torch.from_numpy(mask_patch.copy()).long()
        return image_tensor, mask_tensor

    def _normalize(self, img):
        if img.max() > 1.0 or img.min() < 0.0:
            img = img - img.min()
            denom = img.max() if img.max() != 0 else 1.0
            img = img / denom
        return img.astype(np.float32)

    def _random_crop(self, image, mask):
        dz, dy, dx = image.shape
        p = self.patch_size
        pad_z = max(p - dz, 0)
        pad_y = max(p - dy, 0)
        pad_x = max(p - dx, 0)
        if pad_z or pad_y or pad_x:
            image = np.pad(image, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="constant", constant_values=0)
            mask = np.pad(mask, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="constant", constant_values=0)
            dz, dy, dx = image.shape

        z = random.randint(0, dz - p)
        y = random.randint(0, dy - p)
        x = random.randint(0, dx - p)
        image_patch = image[z : z + p, y : y + p, x : x + p]
        mask_patch = mask[z : z + p, y : y + p, x : x + p]
        return image_patch.astype(np.float32), mask_patch.astype(np.int16)

    def _augment(self, image, mask):
        if random.random() < 0.5:
            image = np.flip(image, axis=2)
            mask = np.flip(mask, axis=2)
        if random.random() < 0.5:
            k = random.choice([1, 2, 3])
            axes = random.choice([(1, 2), (0, 2), (0, 1)])
            image = np.rot90(image, k=k, axes=axes).copy()
            mask = np.rot90(mask, k=k, axes=axes).copy()
        return image, mask
