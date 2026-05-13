import os

import SimpleITK as sitk
import numpy as np

from training.dataset import ToothFairyDataset


def test_dataset_length(tmp_path):
    images_dir = tmp_path / "imagesTr"
    images_dir.mkdir(parents=True)
    labels_dir = tmp_path / "labelsTr"
    labels_dir.mkdir(parents=True)
    
    volume = np.zeros((64, 64, 64), dtype=np.float32)
    mask = np.zeros((64, 64, 64), dtype=np.int16)
    
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(images_dir / "patient_001_0000.mha"))
    sitk.WriteImage(sitk.GetImageFromArray(mask), str(labels_dir / "patient_001.mha"))

    split_file = tmp_path / "train.txt"
    with open(split_file, "w") as f:
        f.write("patient_001\n")

    dataset = ToothFairyDataset(str(split_file), str(tmp_path), patch_size=64, augment=False)
    assert len(dataset) == 1
    image_tensor, mask_tensor = dataset[0]
    assert image_tensor.shape == (1, 64, 64, 64)
    assert mask_tensor.shape == (64, 64, 64)
