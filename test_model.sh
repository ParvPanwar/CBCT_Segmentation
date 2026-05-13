#!/bin/bash
# test_model.sh
# This script runs your trained model on a patient from your unseen Test set!

PATIENT_ID="ToothFairy2P_011"
INPUT_FILE="../Dataset112_ToothFairy2/imagesTr/${PATIENT_ID}_0000.mha"
CHECKPOINT="checkpoints/best_model.pth"
OUTPUT_DIR="demo_output"

echo "=================================================="
echo "Testing Model on unseen patient: $PATIENT_ID"
echo "=================================================="

if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Could not find your model at $CHECKPOINT"
    echo "Please make sure you downloaded best_model.pth from Kaggle and placed it in the checkpoints folder!"
    exit 1
fi

python3 -m inference.run_demo \
    --input "$INPUT_FILE" \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR"

echo "=================================================="
echo "Done! Serve the project root and open dental-cbct-viewer.html:"
echo "python3 -m http.server 8765"
echo "http://localhost:8765/dental-cbct-viewer.html"
echo "=================================================="
