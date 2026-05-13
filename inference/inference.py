import json
import os
from typing import Dict

import nibabel as nib
import numpy as np
import torch
import cc3d
import trimesh
from skimage import measure

from training.model import UNet3D, get_fdi_label_map
from preprocessing.preprocess import preprocess_volume, separate_jaws


# FDI Tooth Numbering System and Classification
FDI_TOOTH_NAMES = {
    11: "Upper Right First Incisor",
    12: "Upper Right Second Incisor",
    13: "Upper Right Cuspid",
    14: "Upper Right First Premolar",
    15: "Upper Right Second Premolar",
    16: "Upper Right First Molar",
    17: "Upper Right Second Molar",
    18: "Upper Right Third Molar",
    21: "Upper Left First Incisor",
    22: "Upper Left Second Incisor",
    23: "Upper Left Cuspid",
    24: "Upper Left First Premolar",
    25: "Upper Left Second Premolar",
    26: "Upper Left First Molar",
    27: "Upper Left Second Molar",
    28: "Upper Left Third Molar",
    31: "Lower Left First Incisor",
    32: "Lower Left Second Incisor",
    33: "Lower Left Cuspid",
    34: "Lower Left First Premolar",
    35: "Lower Left Second Premolar",
    36: "Lower Left First Molar",
    37: "Lower Left Second Molar",
    38: "Lower Left Third Molar",
    41: "Lower Right First Incisor",
    42: "Lower Right Second Incisor",
    43: "Lower Right Cuspid",
    44: "Lower Right First Premolar",
    45: "Lower Right Second Premolar",
    46: "Lower Right First Molar",
    47: "Lower Right Second Molar",
    48: "Lower Right Third Molar",
    40: "Maxilla (Upper Jaw)",
}

TOOTH_CATEGORIES = {
    11: "Natural", 12: "Natural", 13: "Natural", 14: "Natural", 15: "Natural",
    16: "Natural", 17: "Natural", 18: "Natural",
    21: "Natural", 22: "Natural", 23: "Natural", 24: "Natural", 25: "Natural",
    26: "Natural", 27: "Natural", 28: "Natural",
    31: "Natural", 32: "Natural", 33: "Natural", 34: "Natural", 35: "Natural",
    36: "Natural", 37: "Natural", 38: "Natural",
    41: "Natural", 42: "Natural", 43: "Natural", 44: "Natural", 45: "Natural",
    46: "Natural", 47: "Natural", 48: "Natural",
    40: "Anatomical",
}


def _get_label_value_map() -> Dict[int, int]:
    label_map = get_fdi_label_map()
    class_to_value = {0: 0}
    for class_idx, label in label_map.items():
        if isinstance(label, int):
            class_to_value[class_idx] = label
        else:
            class_to_value[class_idx] = 33
    return class_to_value


def _pad_to_divisible(volume, patch_size, stride):
    shape = np.array(volume.shape)
    pad = np.maximum(0, ((np.ceil((shape - patch_size) / stride) * stride + patch_size) - shape).astype(int))
    pad_before = pad // 2
    pad_after = pad - pad_before
    padded = np.pad(volume, list(zip(pad_before, pad_after)), mode="constant", constant_values=0)
    return padded, pad_before, pad_after


def _remove_small_blobs(label_map):
    cleaned = label_map.copy()
    unique_labels = np.unique(label_map)
    for label in unique_labels:
        if label == 0:
            continue
        mask = (label_map == label).astype(np.uint8)
        if np.count_nonzero(mask) == 0:
            continue
        comps = cc3d.connected_components(mask)
        for comp_id in np.unique(comps):
            if comp_id == 0:
                continue
            comp_voxels = np.sum(comps == comp_id)
            if comp_voxels < 50:
                cleaned[comps == comp_id] = 0
    return cleaned


def run_inference(input_path: str, checkpoint_path: str, output_dir: str, device: str = "cpu"):
    os.makedirs(output_dir, exist_ok=True)
    preprocessed_path = os.path.join(output_dir, "scan_preprocessed.nii.gz")
    print("Preprocessing input scan...")
    preprocess_volume(input_path, preprocessed_path)

    print("Loading preprocessed volume...")
    img = nib.load(preprocessed_path)
    volume = img.get_fdata(dtype=np.float32)
    volume = np.clip(volume, 0.0, 1.0)

    print("Preparing model...")
    model = UNet3D(in_channels=1, num_classes=44)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    patch_size = 64
    stride = 32
    padded_volume, pad_before, pad_after = _pad_to_divisible(volume, patch_size, stride)
    output_shape = padded_volume.shape
    prob_accum = np.zeros((44, *output_shape), dtype=np.float32)
    count_accum = np.zeros(output_shape, dtype=np.float32)

    print("Running sliding window inference...")
    with torch.no_grad():
        for z in range(0, output_shape[0] - patch_size + 1, stride):
            for y in range(0, output_shape[1] - patch_size + 1, stride):
                for x in range(0, output_shape[2] - patch_size + 1, stride):
                    patch = padded_volume[z : z + patch_size, y : y + patch_size, x : x + patch_size]
                    tensor = torch.from_numpy(patch.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                    prob_accum[:, z : z + patch_size, y : y + patch_size, x : x + patch_size] += probs
                    count_accum[z : z + patch_size, y : y + patch_size, x : x + patch_size] += 1.0

    print("Combining predictions...")
    count_accum[count_accum == 0] = 1.0
    avg_probs = prob_accum / count_accum
    class_map = np.argmax(avg_probs, axis=0).astype(np.int16)

    label_value_map = _get_label_value_map()
    mask_full = np.zeros_like(class_map, dtype=np.int16)
    for class_idx, label_value in label_value_map.items():
        mask_full[class_map == class_idx] = label_value

    print("Cleaning small components...")
    mask_clean = _remove_small_blobs(mask_full)

    if any(pad_before) or any(pad_after):
        slices = [slice(pb, mask_clean.shape[i] - pa) if pa > 0 else slice(pb, None) for i, (pb, pa) in enumerate(zip(pad_before, pad_after))]
        mask_clean = mask_clean[tuple(slices)]

    scan_out = nib.Nifti1Image(volume.astype(np.float32), np.eye(4))
    mask_full_out = nib.Nifti1Image(mask_clean.astype(np.int16), np.eye(4))
    nib.save(scan_out, os.path.join(output_dir, "scan_preprocessed.nii.gz"))
    nib.save(mask_full_out, os.path.join(output_dir, "mask_full.nii.gz"))

    upper_mask, lower_mask = separate_jaws(mask_clean)
    nib.save(nib.Nifti1Image(upper_mask.astype(np.uint8), np.eye(4)), os.path.join(output_dir, "mask_upper.nii.gz"))
    nib.save(nib.Nifti1Image(lower_mask.astype(np.uint8), np.eye(4)), os.path.join(output_dir, "mask_lower.nii.gz"))

    print("Generating 3D meshes...")
    meshes_dict = {}
    stats = {}
    mesh_metadata = {}
    
    label_names_full = {
        1: "Lower Jawbone", 2: "Upper Jawbone", 3: "Left Inferior Alveolar Canal", 
        4: "Right Inferior Alveolar Canal", 5: "Left Maxillary Sinus", 6: "Right Maxillary Sinus", 
        7: "Pharynx", 8: "Bridge", 9: "Crown", 10: "Implant", 11: "UR1", 12: "UR2", 13: "UR3", 
        14: "UR4", 15: "UR5", 16: "UR6", 17: "UR7", 18: "UR8", 21: "UL1", 22: "UL2", 23: "UL3", 
        24: "UL4", 25: "UL5", 26: "UL6", 27: "UL7", 28: "UL8", 31: "LL1", 32: "LL2", 33: "LL3", 
        34: "LL4", 35: "LL5", 36: "LL6", 37: "LL7", 38: "LL8", 40: "NA", 41: "LR1", 42: "LR2", 
        43: "LR3", 44: "LR4", 45: "LR5", 46: "LR6", 47: "LR7", 48: "LR8"
    }

    for class_idx, label_value in label_value_map.items():
        if label_value == 0:
            continue
        voxels = int(np.sum(mask_clean == label_value))
        stats[str(label_value)] = {"voxel_count": voxels, "present": voxels > 0}
        
        if voxels > 0:
            try:
                verts, faces, normals, _ = measure.marching_cubes(mask_clean == label_value, level=0.5)
                mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
                
                # Assign to dict for scene creation
                meshes_dict[str(label_value)] = mesh
                
                # Determine category
                category = "Natural"
                if label_value in [1, 2, 3, 4, 5, 6, 7]:
                    category = "Anatomical"
                elif label_value in [8, 9, 10]:
                    category = "Restoration"
                elif label_value == 40:
                    category = "Unknown"
                
                mesh_metadata[str(label_value)] = {
                    "fdi_id": str(label_value),
                    "name": label_names_full.get(label_value, "Unknown"),
                    "category": category,
                    "vertices": len(verts),
                    "voxel_count": voxels
                }
                print(f"  Generated mesh for {label_names_full.get(label_value, label_value)}")
            except Exception as e:
                print(f"  Failed to generate mesh for label {label_value}: {e}")

    # Combine all meshes into a single scene and export as GLB
    print("Combining meshes into scene...")
    scene = trimesh.Scene()
    for fdi_id_str, mesh in meshes_dict.items():
        scene.add_geometry(mesh, node_name=f"tooth_{fdi_id_str}", geom_name=f"tooth_{fdi_id_str}")
    
    glb_path = os.path.join(output_dir, "segmentation_meshes.glb")
    scene.export(glb_path)
    print(f"Exported combined meshes to {glb_path}")
    
    # Save mesh metadata for viewer
    metadata_path = os.path.join(output_dir, "mesh_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(mesh_metadata, f, indent=2)
    print(f"Saved mesh metadata to {metadata_path}")

    # Save tooth stats
    stats_path = os.path.join(output_dir, "tooth_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved tooth stats to {stats_path}")

    print("Inference finished.")
    return {
        "scan": os.path.join(output_dir, "scan_preprocessed.nii.gz"),
        "mask_full": os.path.join(output_dir, "mask_full.nii.gz"),
        "mask_upper": os.path.join(output_dir, "mask_upper.nii.gz"),
        "mask_lower": os.path.join(output_dir, "mask_lower.nii.gz"),
        "stats": os.path.join(output_dir, "tooth_stats.json"),
        "meshes": os.path.join(output_dir, "segmentation_meshes.glb"),
        "mesh_metadata": os.path.join(output_dir, "mesh_metadata.json"),
    }
