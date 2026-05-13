import os
from typing import Tuple

import nibabel as nib
import numpy as np
import SimpleITK as sitk


def _read_image(path: str):
    if os.path.isdir(path):
        print("Loading DICOM folder...")
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(path)
        if not series_ids:
            raise ValueError(f"No DICOM series found in {path}")
        series_file_names = reader.GetGDCMSeriesFileNames(path, series_ids[0])
        reader.SetFileNames(series_file_names)
        image = reader.Execute()
    else:
        print(f"Loading volume from {path}...")
        image = sitk.ReadImage(path)
    return image


def preprocess_volume(input_path: str, output_path: str):
    print("Starting preprocessing...")
    image = _read_image(input_path)
    original_spacing = np.array(image.GetSpacing(), dtype=np.float64)
    original_size = np.array(image.GetSize(), dtype=np.int32)
    target_spacing = 0.4
    target_size = np.ceil(original_size * (original_spacing / target_spacing)).astype(int)

    print("Resampling...")
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing((target_spacing, target_spacing, target_spacing))
    resample.SetSize(tuple(int(x) for x in target_size))
    resample.SetOutputDirection(image.GetDirection())
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetInterpolator(sitk.sitkLinear)
    image_resampled = resample.Execute(image)

    print("Converting to numpy array...")
    arr = sitk.GetArrayFromImage(image_resampled).astype(np.float32)
    arr = np.clip(arr, -1000.0, 3000.0)
    arr = (arr + 1000.0) / 4000.0
    arr = np.clip(arr, 0.0, 1.0)

    print(f"Saving preprocessed volume to {output_path}...")
    img_nib = nib.Nifti1Image(arr.astype(np.float32), np.eye(4))
    nib.save(img_nib, output_path)
    print("Done.")


def separate_jaws(mask_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    upper_labels = list(range(11, 19)) + list(range(21, 29))
    lower_labels = list(range(31, 39)) + list(range(41, 49))
    upper_mask = np.isin(mask_array, upper_labels).astype(np.uint8)
    lower_mask = np.isin(mask_array, lower_labels).astype(np.uint8)
    return upper_mask, lower_mask
