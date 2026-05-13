import argparse
import os
import tempfile

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import nibabel as nib
import numpy as np
import torch

from inference.inference import run_inference


def create_dummy_volume(output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print("Creating dummy CBCT volume...")
    volume = np.random.rand(100, 100, 100).astype(np.float32)
    img = nib.Nifti1Image(volume, np.eye(4))
    nib.save(img, output_path)
    print(f"Saved dummy volume to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Run demo inference on a CBCT volume")
    parser.add_argument("--input", help="Input CBCT file or DICOM folder")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    default_device = "mps" if torch.backends.mps.is_available() else "cpu"
    parser.add_argument("--device", default=default_device, help="Device to run inference on")
    args = parser.parse_args()

    if args.input:
        input_path = args.input
    else:
        demo_path = os.path.join("demo", "dummy_cbct.nii.gz")
        input_path = create_dummy_volume(demo_path)

    print("Starting inference demo...")
    output_files = run_inference(input_path, args.checkpoint, args.output_dir, device=args.device)
    print("Inference completed.")
    print("Saved outputs:")
    for key, path in output_files.items():
        print(f"  {key}: {path}")
    print("Done! Check the output folder. Serve the project root and open dental-cbct-viewer.html to see results.")


if __name__ == "__main__":
    main()
