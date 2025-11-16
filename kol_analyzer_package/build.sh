#!/bin/bash
# Build script for KOL Analyzer package

set -e

echo "🔨 Building KOL Analyzer package..."

# Check if model files exist
if [ ! -f "kol_analyzer/kol_data/kols.json" ]; then
    echo "❌ Error: kols.json not found!"
    echo "Please copy kol_detect/kols.json to kol_analyzer/kol_data/"
    exit 1
fi

if [ ! -f "kol_analyzer/aspect_model/best_model.pt" ]; then
    echo "❌ Error: best_model.pt not found!"
    echo "Please copy model_aspect/best_model.pt to kol_analyzer/aspect_model/"
    exit 1
fi

if [ ! -f "kol_analyzer/aspect_model/config.json" ]; then
    echo "❌ Error: config.json not found!"
    echo "Please copy model_aspect/config.json to kol_analyzer/aspect_model/"
    exit 1
fi

# Clean previous builds
echo "🧹 Cleaning previous builds..."
rm -rf build dist *.egg-info

# Install build dependencies
echo "📦 Installing build dependencies..."
pip install build wheel

# Build package
echo "🏗️  Building package..."
python -m build

# Check build
if [ -f "dist/kol_analyzer-1.0.0-py3-none-any.whl" ]; then
    echo ""
    echo "✅ Package built successfully!"
    echo ""
    echo "📦 Package location:"
    echo "   dist/kol_analyzer-1.0.0-py3-none-any.whl"
    echo ""
    echo "📊 Package size:"
    ls -lh dist/kol_analyzer-1.0.0-py3-none-any.whl
    echo ""
    echo "🚀 To install:"
    echo "   pip install dist/kol_analyzer-1.0.0-py3-none-any.whl"
    echo "   python -m spacy download en_core_web_trf"
else
    echo "❌ Build failed!"
    exit 1
fi
