#!/bin/bash

# DeepSeek-OCR Setup Script for MacBook
# This script sets up DeepSeek-OCR to run on MacBook (Apple Silicon or Intel)
# Adapted from the official CUDA-based installation

set -e  # Exit on error

echo "==================================="
echo "DeepSeek-OCR MacBook Setup"
echo "==================================="
echo ""

# Check Python version
echo "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $PYTHON_VERSION"

# Recommend Python 3.12 but allow 3.9+
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 9 ]); then
    echo "ERROR: Python 3.9 or higher is required. Found Python $PYTHON_VERSION"
    exit 1
fi

if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 12 ]; then
    echo "WARNING: Python 3.12.x is recommended. You have Python $PYTHON_VERSION"
    echo "Continuing anyway, but you may encounter issues..."
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Removing..."
    rm -rf venv
fi

python3 -m venv venv
source venv/bin/activate

echo "Virtual environment created and activated."
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip
echo ""

# Install PyTorch
echo "Installing PyTorch..."
echo "Note: Installing CPU/MPS version (no CUDA required for MacBook)"
echo ""

# Detect platform
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS - install with MPS support
    echo "Detected macOS - installing PyTorch with MPS support..."
    pip install torch torchvision torchaudio
else
    # Linux or other - install CPU version
    echo "Detected Linux/other - installing PyTorch CPU version..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

echo ""
echo "PyTorch installed successfully."
echo ""

# Install transformers and other dependencies from DeepSeek-OCR requirements
echo "Installing DeepSeek-OCR dependencies..."
echo ""

# Install from the cloned repo's requirements.txt
if [ -f "deepseek-ocr/requirements.txt" ]; then
    pip install -r deepseek-ocr/requirements.txt
else
    echo "Warning: deepseek-ocr/requirements.txt not found. Installing manually..."
    pip install transformers==4.46.3
    pip install tokenizers==0.20.3
    pip install PyMuPDF
    pip install img2pdf
    pip install einops
    pip install easydict
    pip install addict
    pip install Pillow
    pip install numpy
fi

echo ""
echo "==================================="
echo "Setup Complete!"
echo "==================================="
echo ""
echo "IMPORTANT NOTES:"
echo "1. Flash Attention was SKIPPED (CUDA-only, not needed for MacBook)"
echo "2. The model will use 'eager' attention implementation instead"
echo "3. Performance will be slower than CUDA but should work on CPU/MPS"
echo "4. Memory usage: ~6-12GB RAM depending on image size"
echo ""
echo "To activate the environment later, run:"
echo "  source venv/bin/activate"
echo ""
echo "Next steps:"
echo "  1. Ensure you have an image file to test with"
echo "  2. Run: python run_ocr.py <path_to_image>"
echo ""
