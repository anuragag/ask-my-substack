#!/usr/bin/env python3
"""
DeepSeek-OCR Runner for MacBook
Adapted from the official DeepSeek-OCR transformers implementation
to work on MacBook (CPU/MPS) without CUDA or Flash Attention
"""

import argparse
import os
import sys
import torch
from transformers import AutoModel, AutoTokenizer
from pathlib import Path
import time

def detect_device():
    """
    Detect the best available device for the current system.
    Priority: MPS (Apple Silicon) > CUDA > CPU
    """
    if torch.cuda.is_available():
        device = "cuda"
        print("✓ CUDA GPU detected")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("✓ Apple MPS (Metal Performance Shaders) detected")
    else:
        device = "cpu"
        print("✓ Using CPU (this will be slower)")

    return device

def load_model(model_name='deepseek-ai/DeepSeek-OCR', device='cpu'):
    """
    Load the DeepSeek-OCR model and tokenizer.
    Uses eager attention instead of flash_attention_2 for MacBook compatibility.
    """
    print(f"\nLoading model: {model_name}")
    print("This may take a few minutes on first run (downloading ~6GB)...\n")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    # Load model with eager attention (not flash_attention_2)
    print("Loading model...")
    print("Using 'eager' attention implementation (MacBook compatible)")

    model = AutoModel.from_pretrained(
        model_name,
        _attn_implementation='eager',  # KEY: Use eager instead of flash_attention_2
        trust_remote_code=True,
        use_safetensors=True
    )

    # Move to device and set precision
    print(f"Moving model to {device}...")
    model = model.eval()

    # Use bfloat16 for better memory efficiency (if supported)
    if device == "cpu":
        # CPU may not support bfloat16, use float32
        print("Using float32 precision for CPU")
        model = model.to(torch.float32)
    else:
        try:
            print("Using bfloat16 precision for better memory efficiency")
            model = model.to(torch.bfloat16)
        except Exception as e:
            print(f"Warning: Could not use bfloat16, falling back to float32: {e}")
            model = model.to(torch.float32)

    # Move to device
    if device == "cuda":
        model = model.cuda()
    elif device == "mps":
        model = model.to("mps")
    else:
        model = model.cpu()

    print("✓ Model loaded successfully!\n")
    return model, tokenizer

def run_ocr(model, tokenizer, image_path, output_dir='output', mode='base', prompt_type='markdown'):
    """
    Run OCR on an image using DeepSeek-OCR.

    Args:
        model: Loaded DeepSeek-OCR model
        tokenizer: Loaded tokenizer
        image_path: Path to input image
        output_dir: Directory to save results
        mode: Inference mode (tiny/small/base/large/gundam)
        prompt_type: Type of prompt (markdown/ocr/free/figure/describe)
    """
    # Ensure image exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Set prompt based on type
    prompts = {
        'markdown': "<image>\n<|grounding|>Convert the document to markdown.",
        'ocr': "<image>\n<|grounding|>OCR this image.",
        'free': "<image>\nFree OCR.",
        'figure': "<image>\nParse the figure.",
        'describe': "<image>\nDescribe this image in detail."
    }
    prompt = prompts.get(prompt_type, prompts['markdown'])

    # Set inference parameters based on mode
    modes = {
        'tiny': {'base_size': 512, 'image_size': 512, 'crop_mode': False},
        'small': {'base_size': 640, 'image_size': 640, 'crop_mode': False},
        'base': {'base_size': 1024, 'image_size': 1024, 'crop_mode': False},
        'large': {'base_size': 1280, 'image_size': 1280, 'crop_mode': False},
        'gundam': {'base_size': 1024, 'image_size': 640, 'crop_mode': True},
    }

    if mode not in modes:
        print(f"Warning: Unknown mode '{mode}', using 'base'")
        mode = 'base'

    params = modes[mode]

    print(f"Running OCR on: {image_path}")
    print(f"Mode: {mode} ({params['base_size']}x{params['image_size']})")
    print(f"Prompt type: {prompt_type}")
    print(f"Output directory: {output_dir}")
    print("\nProcessing (this may take a few minutes on CPU/MPS)...\n")

    start_time = time.time()

    # Run inference using the model's infer method
    try:
        result = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=output_dir,
            base_size=params['base_size'],
            image_size=params['image_size'],
            crop_mode=params['crop_mode'],
            save_results=True,
            test_compress=True
        )

        elapsed_time = time.time() - start_time

        print(f"\n✓ OCR completed in {elapsed_time:.2f} seconds!")
        print(f"\nResults saved to: {output_dir}/")
        print("\nExtracted text preview (first 500 chars):")
        print("-" * 80)
        if result:
            print(result[:500] if len(result) > 500 else result)
            if len(result) > 500:
                print("\n... (truncated, see output files for full text)")
        print("-" * 80)

        return result

    except Exception as e:
        print(f"\n✗ Error during OCR: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    parser = argparse.ArgumentParser(
        description='Run DeepSeek-OCR on an image (MacBook compatible)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_ocr.py image.jpg
  python run_ocr.py document.png --mode small --prompt ocr
  python run_ocr.py scan.pdf --output results/ --mode gundam

Modes:
  tiny   - 512x512   (64 vision tokens, fastest)
  small  - 640x640   (100 vision tokens)
  base   - 1024x1024 (256 vision tokens, default)
  large  - 1280x1280 (400 vision tokens, highest quality)
  gundam - dynamic resolution (adaptive)

Prompt types:
  markdown - Convert document to markdown (default)
  ocr      - General OCR
  free     - Free OCR without layout
  figure   - Parse figures/charts
  describe - Detailed image description
        """
    )

    parser.add_argument('image', help='Path to image file')
    parser.add_argument('--output', '-o', default='output', help='Output directory (default: output/)')
    parser.add_argument('--mode', '-m', default='base',
                       choices=['tiny', 'small', 'base', 'large', 'gundam'],
                       help='Inference mode (default: base)')
    parser.add_argument('--prompt', '-p', default='markdown',
                       choices=['markdown', 'ocr', 'free', 'figure', 'describe'],
                       help='Prompt type (default: markdown)')
    parser.add_argument('--model', default='deepseek-ai/DeepSeek-OCR',
                       help='Model name or path (default: deepseek-ai/DeepSeek-OCR)')

    args = parser.parse_args()

    print("=" * 80)
    print("DeepSeek-OCR Runner (MacBook Edition)")
    print("=" * 80)

    # Detect device
    device = detect_device()

    # Load model
    try:
        model, tokenizer = load_model(args.model, device)
    except Exception as e:
        print(f"\n✗ Failed to load model: {e}")
        print("\nMake sure you've run setup.sh first!")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Run OCR
    result = run_ocr(
        model,
        tokenizer,
        args.image,
        args.output,
        args.mode,
        args.prompt
    )

    if result is None:
        sys.exit(1)

    print("\n" + "=" * 80)
    print("✓ Done!")
    print("=" * 80)

if __name__ == "__main__":
    main()
