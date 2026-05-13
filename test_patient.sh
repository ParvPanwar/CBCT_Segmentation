#!/bin/bash

PATIENT_NAME=$1

if [ -z "$PATIENT_NAME" ]; then
    echo "Usage: ./test_patient.sh <patient_id>"
    echo "Example: ./test_patient.sh ToothFairy2P_001"
    exit 1
fi

echo "=================================================="
echo "Testing Model on patient: $PATIENT_NAME"
echo "=================================================="

# Create output directory for this patient
OUTPUT_DIR="demo_output/$PATIENT_NAME"
mkdir -p "$OUTPUT_DIR"

# Run inference using the demo wrapper
python3 -m inference.run_demo \
    --input "../Dataset112_ToothFairy2/imagesTr/${PATIENT_NAME}_0000.mha" \
    --checkpoint "checkpoints/best_model.pth" \
    --output_dir "$OUTPUT_DIR"

echo "=================================================="
echo "Done! Load these files into the viewer:"
echo "GLB: $OUTPUT_DIR/segmentation_meshes.glb"
echo "Metadata: $OUTPUT_DIR/mesh_metadata.json"
echo "=================================================="
