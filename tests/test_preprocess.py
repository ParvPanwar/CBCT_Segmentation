import os

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from preprocessing.preprocess import preprocess_volume, separate_jaws


def test_preprocess_volume(tmp_path):
    data = np.random.randn(20, 20, 20).astype(np.float32)
    image = sitk.GetImageFromArray(data)
    input_path = tmp_path / "input.nii.gz"
    sitk.WriteImage(image, str(input_path))
    output_path = tmp_path / "output.nii.gz"

    preprocess_volume(str(input_path), str(output_path))

    assert os.path.exists(output_path)
    loaded = nib.load(str(output_path)).get_fdata()
    assert loaded.ndim == 3
    assert loaded.max() <= 1.0
    assert loaded.min() >= 0.0


def test_separate_jaws():
    mask = np.zeros((8, 8, 8), dtype=np.int16)
    mask[0, 0, 0] = 11
    mask[1, 1, 1] = 31
    upper, lower = separate_jaws(mask)
    assert upper.shape == mask.shape
    assert lower.shape == mask.shape
    assert upper[0, 0, 0] == 1
    assert lower[1, 1, 1] == 1
