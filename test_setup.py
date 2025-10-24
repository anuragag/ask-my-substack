#!/usr/bin/env python3
"""
Quick test script to verify DeepSeek-OCR setup
Tests that all required packages are installed correctly
"""

import sys

def test_imports():
    """Test that all required packages can be imported"""
    print("Testing package imports...")
    print("-" * 60)

    packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Hugging Face Transformers'),
        ('tokenizers', 'Tokenizers'),
        ('PIL', 'Pillow'),
        ('numpy', 'NumPy'),
        ('einops', 'Einops'),
        ('easydict', 'EasyDict'),
        ('addict', 'Addict'),
    ]

    failed = []
    for package, name in packages:
        try:
            __import__(package)
            print(f"✓ {name:30s} - OK")
        except ImportError as e:
            print(f"✗ {name:30s} - FAILED: {e}")
            failed.append(name)

    print("-" * 60)

    if failed:
        print(f"\n✗ {len(failed)} package(s) failed to import:")
        for name in failed:
            print(f"  - {name}")
        return False
    else:
        print("\n✓ All packages imported successfully!")
        return True

def test_torch():
    """Test PyTorch and device availability"""
    print("\nTesting PyTorch setup...")
    print("-" * 60)

    import torch

    print(f"PyTorch version: {torch.__version__}")

    # Check CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
    else:
        print("○ CUDA not available (expected on MacBook)")

    # Check MPS
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("✓ MPS (Metal Performance Shaders) available")
        print("  This is Apple Silicon GPU acceleration")
    else:
        print("○ MPS not available")

    # Check bfloat16 support
    try:
        test_tensor = torch.tensor([1.0], dtype=torch.bfloat16)
        print("✓ bfloat16 supported")
    except Exception as e:
        print(f"○ bfloat16 not supported: {e}")

    print("-" * 60)
    return True

def test_transformers():
    """Test transformers library"""
    print("\nTesting Transformers library...")
    print("-" * 60)

    from transformers import __version__ as transformers_version
    print(f"Transformers version: {transformers_version}")

    # Check if we can import AutoModel and AutoTokenizer
    try:
        from transformers import AutoModel, AutoTokenizer
        print("✓ AutoModel and AutoTokenizer available")
    except ImportError as e:
        print(f"✗ Failed to import: {e}")
        return False

    print("-" * 60)
    return True

def main():
    print("=" * 60)
    print("DeepSeek-OCR Setup Test")
    print("=" * 60)
    print()

    success = True

    # Test imports
    if not test_imports():
        success = False

    # Test PyTorch
    if not test_torch():
        success = False

    # Test transformers
    if not test_transformers():
        success = False

    print("\n" + "=" * 60)
    if success:
        print("✓ Setup test PASSED!")
        print("=" * 60)
        print("\nYou're ready to run DeepSeek-OCR!")
        print("Try: python run_ocr.py <path_to_image>")
        return 0
    else:
        print("✗ Setup test FAILED!")
        print("=" * 60)
        print("\nPlease run setup.sh again or check the error messages above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
