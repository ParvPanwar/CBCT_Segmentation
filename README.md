# CBCT Tooth Segmentation

This project is a compact ToothFairy2 CBCT segmentation pipeline. It trains and runs a small PyTorch 3D U-Net, exports NIfTI masks, converts detected labels into GLB meshes, and visualizes the scan/masks/meshes in a browser viewer.

## Dataset

The code expects the nnU-Net-style ToothFairy2 layout used in this workspace:

```text
../Dataset112_ToothFairy2/
├── imagesTr/
│   ├── ToothFairy2P_001_0000.mha
│   └── ...
├── labelsTr/
│   ├── ToothFairy2P_001.mha
│   └── ...
└── dataset-metadata.json
```

Patient split files live in `data/train.txt`, `data/val.txt`, and `data/test.txt`. To regenerate them, run:

```bash
python3 preprocessing/prepare_splits.py --data_root ../Dataset112_ToothFairy2
```

The split script scans `imagesTr/*_0000.mha` and keeps only patients that also have a matching `labelsTr/*.mha`.

## How It Works

1. `preprocessing/preprocess.py` reads `.mha` or a DICOM folder, resamples to `0.4 mm` isotropic spacing, clips intensities to `[-1000, 3000]`, normalizes to `[0, 1]`, and writes `scan_preprocessed.nii.gz`.
2. `training/dataset.py` loads `imagesTr` and `labelsTr`, remaps raw ToothFairy2 labels to contiguous class IDs, crops `64x64x64` patches, and applies simple augmentation.
3. `training/model.py` defines a small 3D U-Net with `44` output classes.
4. `training/train.py` trains with cross entropy plus Dice loss and saves checkpoints in `checkpoints/`.
5. `inference/inference.py` runs sliding-window inference, maps contiguous predictions back to ToothFairy2 label values, removes small components, writes masks, and generates meshes with marching cubes.
6. `dental-cbct-viewer.html` displays the scan, masks, GLB meshes, metadata, FDI labels, jaw separation, and restoration/pathology status labels where that data exists.

Pipeline:

```text
ToothFairy2 .mha -> preprocess -> 3D U-Net -> cleaned label mask -> NIfTI masks + GLB meshes + JSON metadata -> viewer
```

## Supported File Formats

For model testing/inference:

- `.mha` CBCT volume files are the tested/default input format.
- DICOM folders are supported by `preprocessing/preprocess.py`.
- Other SimpleITK-readable medical image formats may work, but they are not the primary tested path.

For ToothFairy2-style training:

- Images: `imagesTr/<patient_id>_0000.mha`
- Labels: `labelsTr/<patient_id>.mha`

For viewer upload:

- Scan volume: `.nii`, `.nii.gz`
- Masks: `.nii`, `.nii.gz`
- 3D mesh: `.glb`, `.gltf`
- Metadata/statistics: `.json`

## Setup

Install Python dependencies from the project root:

```bash
pip install -r requirements.txt
```

On Apple Silicon, inference may use MPS. Some unsupported PyTorch MPS ops fall back to CPU; this is expected and may be slower.

Optional Docker build:

```bash
docker build -t cbct_segmentation .
```

## Training

Check `config.yaml` before training. The current config points at:

```text
data_root: /kaggle/input/datasets/parvpanwar/toothfairy2
```

For local training on this machine, change `data_root` to the local dataset path, for example:

```text
data_root: ../Dataset112_ToothFairy2
```

Then run:

```bash
python3 training/train.py
```

Training uses `data/train.txt` and `data/val.txt`, runs for the configured number of epochs, and saves checkpoints into `checkpoints/`.

## Running Inference

The easiest way to test a patient is:

```bash
./test_patient.sh ToothFairy2P_028
```

Inference outputs are stored under:

```text
demo_output/<patient_id>/
```

That script reads:

```text
../Dataset112_ToothFairy2/imagesTr/ToothFairy2P_028_0000.mha
```

and writes:

```text
demo_output/ToothFairy2P_028/
├── scan_preprocessed.nii.gz
├── mask_full.nii.gz
├── mask_upper.nii.gz
├── mask_lower.nii.gz
├── segmentation_meshes.glb
├── mesh_metadata.json
└── tooth_stats.json
```

You can also call the inference module directly:

```bash
python3 -m inference.run_demo \
  --input ../Dataset112_ToothFairy2/imagesTr/ToothFairy2P_028_0000.mha \
  --checkpoint checkpoints/best_model.pth \
  --output_dir demo_output/ToothFairy2P_028
```

If `--input` is omitted, `run_demo.py` creates a random synthetic volume. That is only useful as a code smoke test, not a meaningful dental segmentation result.

## Output Files

Each patient run creates its own folder. For example, running `./test_patient.sh ToothFairy2P_028` stores results in:

```text
/Users/parv/Desktop/cbct/cbct_segmentation 2/demo_output/ToothFairy2P_028/
```

Use this folder when loading files into the viewer.

`mesh_metadata.json` is keyed by segmentation label. Example:

```json
{
  "9": {
    "fdi_id": "9",
    "name": "Crown",
    "category": "Restoration",
    "vertices": 24968,
    "voxel_count": 14901
  }
}
```

`tooth_stats.json` records each label's voxel count and whether it is present.

Important label categories:

- `1-7`: anatomical structures such as jawbone, canals, sinuses, and pharynx
- `8-10`: restorations such as bridge, crown, and implant
- `11-18`, `21-28`, `31-38`, `41-48`: FDI teeth
- `40`: special/non-applicable label

## Visualization

For the current full viewer, serve the project root and open the root HTML file:

```bash
python3 -m http.server 8765
```

Then open:

```text
http://localhost:8765/dental-cbct-viewer.html
```

Using `http://localhost` is recommended for consistent local file loading and browser module behavior; opening the file directly with `file://` can behave differently across browsers.

The viewer can load:

- `scan_preprocessed.nii.gz`
- `mask_full.nii.gz`
- `mask_upper.nii.gz`
- `mask_lower.nii.gz`
- `segmentation_meshes.glb`
- `mesh_metadata.json`
- `tooth_stats.json`

It displays FDI IDs when FDI teeth are present, restoration/pathology/healthy/missing labels, jaw separation controls, a legend, and a selectable table of labels.

## Current Model Behavior

The code supports the full ToothFairy2 label map and FDI tooth IDs, but the available checkpoint should be judged by its actual predictions. In tests run on `ToothFairy2P_001` and `ToothFairy2P_028`, the generated meshes were:

- `1` Lower Jawbone - Anatomical
- `7` Pharynx - Anatomical
- `9` Crown - Restoration

The viewer can show individual FDI teeth if the model predicts labels such as `11`, `12`, `21`, etc., but those labels were not produced in the checked demo outputs. Restoration/pathology labels also depend on data in `mesh_metadata.json` or `tooth_stats.json`; ToothFairy2 does not provide rich caries/pathology descriptions by default.

## Notes

- Sliding-window inference can be slow on CPU.
- GLB mesh size depends on the predicted structures; recent demo outputs were around `16 MB`.
- The project includes older documentation files from earlier viewer iterations. Treat this README and the current `dental-cbct-viewer.html` as the up-to-date workflow.
