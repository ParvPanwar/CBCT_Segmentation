#!/bin/bash
# Test script for the 3D Mesh Viewer implementation
# This script demonstrates how to run inference with mesh generation

echo "=========================================="
echo "3D CBCT Mesh Viewer - Test Script"
echo "=========================================="
echo

# Check if running from correct directory
if [ ! -f "inference/inference.py" ]; then
    echo "❌ Error: Please run this script from the cbct_segmentation 2 directory"
    exit 1
fi

# Configuration
CHECKPOINT="checkpoints/best_model.pth"
OUTPUT_DIR="test_output_demo"
DEVICE="${1:-mps}"  # Default to MPS (Apple Silicon), override with 'cuda' or 'cpu'

echo "🔧 Configuration:"
echo "   Checkpoint: $CHECKPOINT"
echo "   Output Dir: $OUTPUT_DIR"
echo "   Device: $DEVICE"
echo

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Error: Checkpoint not found at $CHECKPOINT"
    exit 1
fi

echo "📁 Creating output directory..."
mkdir -p "$OUTPUT_DIR"

echo
echo "🧬 Running inference with mesh generation..."
echo "   This will:"
echo "   ✓ Preprocess the CBCT scan"
echo "   ✓ Run the segmentation model"
echo "   ✓ Generate 3D meshes using Marching Cubes"
echo "   ✓ Simplify meshes (reduce polygon count)"
echo "   ✓ Export as GLB format"
echo "   ✓ Generate metadata"
echo

python -m inference.run_demo \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE"

if [ $? -ne 0 ]; then
    echo "❌ Inference failed!"
    exit 1
fi

echo
echo "✅ Inference completed successfully!"
echo

# Check generated files
echo "📦 Generated files:"
if [ -f "$OUTPUT_DIR/segmentation_meshes.glb" ]; then
    GLB_SIZE=$(ls -lh "$OUTPUT_DIR/segmentation_meshes.glb" | awk '{print $5}')
    echo "   ✓ segmentation_meshes.glb ($GLB_SIZE)"
else
    echo "   ✗ segmentation_meshes.glb (NOT FOUND)"
fi

if [ -f "$OUTPUT_DIR/mesh_metadata.json" ]; then
    echo "   ✓ mesh_metadata.json"
else
    echo "   ✗ mesh_metadata.json (NOT FOUND)"
fi

if [ -f "$OUTPUT_DIR/scan_preprocessed.nii.gz" ]; then
    echo "   ✓ scan_preprocessed.nii.gz"
fi

if [ -f "$OUTPUT_DIR/mask_full.nii.gz" ]; then
    echo "   ✓ mask_full.nii.gz"
fi

if [ -f "$OUTPUT_DIR/tooth_stats.json" ]; then
    echo "   ✓ tooth_stats.json"
fi

echo
echo "=========================================="
echo "🎉 Next Steps:"
echo "=========================================="
echo
echo "1. Open the viewer in your browser:"
echo "   python3 -m http.server 8765"
echo "   http://localhost:8765/dental-cbct-viewer.html"
echo
echo "2. Load the generated files:"
echo "   - Meshes: $OUTPUT_DIR/segmentation_meshes.glb"
echo "   - Metadata: $OUTPUT_DIR/mesh_metadata.json"
echo
echo "3. Interact with the 3D model:"
echo "   - Hover over teeth to see FDI IDs"
echo "   - Click to select and view details"
echo "   - Drag to rotate, scroll to zoom"
echo
echo "=========================================="
