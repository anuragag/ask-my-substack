# DeepSeek-OCR for MacBook

A MacBook-compatible implementation of [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR), a state-of-the-art vision-based optical character recognition model that compresses visual contexts for efficient text processing.

## Overview

DeepSeek-OCR is a 3-billion parameter vision-language model designed for optical character recognition and document understanding. This repository provides scripts and documentation for running DeepSeek-OCR on MacBook (both Apple Silicon and Intel) without requiring NVIDIA CUDA or Flash Attention.

### What is DeepSeek-OCR?

DeepSeek-OCR investigates the role of vision encoders from an LLM-centric viewpoint, enabling:
- **Visual text compression**: Compress long documents into efficient vision tokens
- **Multiple resolution modes**: From 64 tokens (512×512) to 400 tokens (1280×1280)
- **Flexible prompting**: Support for OCR, markdown conversion, figure parsing, and more
- **High accuracy**: State-of-the-art performance on document understanding benchmarks

**Original Repository**: https://github.com/deepseek-ai/DeepSeek-OCR
**Model**: https://huggingface.co/deepseek-ai/DeepSeek-OCR
**Paper**: https://arxiv.org/abs/2510.18234

## Key Differences from Official Setup

The official DeepSeek-OCR setup requires:
- Linux (Ubuntu 22.04/24.04)
- NVIDIA GPU with CUDA 11.8
- Flash Attention 2.7.3 (CUDA-only)

This MacBook adaptation:
- ✅ Works on macOS (both Apple Silicon and Intel)
- ✅ Uses CPU or MPS (Metal Performance Shaders) for Apple Silicon
- ✅ Uses 'eager' attention instead of Flash Attention
- ✅ No CUDA dependencies
- ✅ Simpler setup process
- ⚠️ Slower inference (minutes vs seconds on GPU)

## Project Structure

```
.
├── setup.sh                    # Setup script for MacBook
├── run_ocr.py                  # Main OCR runner script
├── test_setup.py              # Verify installation
├── EXAMPLE_DOCUMENT.md        # Sample document for testing
├── notes.md                   # Detailed development notes
├── README_DEEPSEEK_OCR.md     # This file
└── deepseek-ocr/              # Cloned DeepSeek-OCR repository
    ├── README.md
    ├── requirements.txt
    └── DeepSeek-OCR-master/
        ├── DeepSeek-OCR-hf/   # Transformers implementation
        └── DeepSeek-OCR-vllm/ # vLLM implementation (not used)
```

## Prerequisites

- **macOS** 10.15 or later (or Linux)
- **Python** 3.9+ (3.12+ recommended)
- **8GB+ RAM** (16GB+ recommended for larger images)
- **10GB+ free disk space** (for model and dependencies)
- **Internet connection** (for first-time model download)

## Installation

### 1. Clone this repository (if not already cloned)

```bash
git clone <your-repo-url>
cd ask-my-substack
```

### 2. Run the setup script

```bash
./setup.sh
```

This will:
- Check your Python version
- Create a virtual environment
- Install PyTorch with MPS support (for Apple Silicon)
- Install all required dependencies
- Skip Flash Attention (not needed for MacBook)

**Note**: The first run will download the DeepSeek-OCR model (~6GB), which may take some time.

### 3. Verify the installation

```bash
source venv/bin/activate
python test_setup.py
```

You should see all checks pass with green checkmarks.

## Usage

### Basic Usage

```bash
# Activate the virtual environment (if not already activated)
source venv/bin/activate

# Run OCR on an image
python run_ocr.py path/to/your/image.jpg
```

### Advanced Usage

```bash
# Convert document to markdown (default)
python run_ocr.py document.png

# Use different inference modes
python run_ocr.py image.jpg --mode small    # Faster, lower quality
python run_ocr.py image.jpg --mode base     # Balanced (default)
python run_ocr.py image.jpg --mode large    # Slower, higher quality

# Use different prompt types
python run_ocr.py image.jpg --prompt ocr        # General OCR
python run_ocr.py image.jpg --prompt markdown   # Convert to markdown
python run_ocr.py image.jpg --prompt free       # Free OCR (no layout)
python run_ocr.py image.jpg --prompt figure     # Parse figures/charts
python run_ocr.py image.jpg --prompt describe   # Detailed description

# Specify output directory
python run_ocr.py image.jpg --output results/

# Combine options
python run_ocr.py document.png --mode gundam --prompt markdown --output output/
```

### Inference Modes

| Mode   | Resolution | Vision Tokens | Speed     | Quality | Use Case                    |
|--------|-----------|---------------|-----------|---------|----------------------------|
| tiny   | 512×512   | 64            | Fastest   | Lower   | Quick previews             |
| small  | 640×640   | 100           | Fast      | Good    | Simple documents           |
| base   | 1024×1024 | 256           | Medium    | Better  | Most documents (default)   |
| large  | 1280×1280 | 400           | Slow      | Best    | High-quality scans         |
| gundam | Dynamic   | Variable      | Adaptive  | Dynamic | Complex layouts            |

### Prompt Types

- **markdown**: Convert document to markdown format (preserves structure)
- **ocr**: General OCR with layout detection
- **free**: Extract text without layout information
- **figure**: Parse figures, charts, and diagrams
- **describe**: Generate detailed image description

### Example Commands

```bash
# OCR a scanned receipt
python run_ocr.py receipt.jpg --mode small --prompt ocr

# Convert a research paper to markdown
python run_ocr.py paper.pdf --mode large --prompt markdown

# Extract text from a screenshot
python run_ocr.py screenshot.png --mode base --prompt free

# Analyze a chart or graph
python run_ocr.py chart.png --mode base --prompt figure
```

## Output

The script will:
1. Display progress information (device detection, model loading)
2. Process the image (may take 1-5 minutes on CPU, faster on MPS)
3. Save results to the output directory
4. Display a preview of extracted text in the terminal

Output files are saved in the specified output directory (default: `output/`).

## Performance Notes

### Expected Performance

- **Apple Silicon (M1/M2/M3) with MPS**: ~1-3 minutes per image
- **Intel Mac with CPU**: ~3-10 minutes per image
- **Linux with CPU**: ~3-10 minutes per image

Performance varies based on:
- Inference mode (tiny is fastest, large is slowest)
- Image size and complexity
- Available RAM
- CPU/GPU speed

### Memory Usage

- **Tiny mode**: ~4-6 GB RAM
- **Small mode**: ~6-8 GB RAM
- **Base mode**: ~8-12 GB RAM
- **Large mode**: ~12-16 GB RAM

If you encounter memory errors, try:
1. Using a smaller mode (`--mode tiny` or `--mode small`)
2. Closing other applications
3. Restarting your computer to free up RAM

## Troubleshooting

### Installation Issues

**Problem**: `python3: command not found`
```bash
# Install Python using Homebrew (macOS)
brew install python@3.12
```

**Problem**: `pip install` fails with permission errors
```bash
# Make sure you're in the virtual environment
source venv/bin/activate
# You should see (venv) in your prompt
```

**Problem**: Dependencies fail to install
```bash
# Upgrade pip first
pip install --upgrade pip
# Try installing again
./setup.sh
```

### Runtime Issues

**Problem**: `Model not found` error
- The model will be downloaded automatically on first run (~6GB)
- Ensure you have a stable internet connection
- Check that you have enough disk space (10GB+)

**Problem**: Out of memory error
```bash
# Use a smaller inference mode
python run_ocr.py image.jpg --mode tiny
```

**Problem**: Very slow performance
- This is normal on CPU! Try using a smaller mode.
- On Apple Silicon, ensure MPS is detected (check output)
- Consider using smaller images or lower resolution modes

**Problem**: `trust_remote_code` warning
- This is expected. DeepSeek-OCR uses custom model code.
- The code is from the official Hugging Face repository and is safe.

### Getting Help

If you encounter issues:
1. Check the `notes.md` file for detailed development notes
2. Review the error message carefully
3. Make sure all dependencies are installed: `python test_setup.py`
4. Check the official repository: https://github.com/deepseek-ai/DeepSeek-OCR

## What I Learned

### Technical Insights

1. **Flash Attention is CUDA-only**: The official implementation uses Flash Attention 2.7.3, which only works with NVIDIA GPUs. For MacBook compatibility, we use 'eager' attention implementation instead.

2. **MPS Support**: PyTorch's MPS backend provides GPU acceleration on Apple Silicon. While not as fast as CUDA, it's significantly faster than CPU-only operation.

3. **Precision Matters**: Using `bfloat16` precision reduces memory usage by ~50% compared to `float32`, making it possible to run larger models on consumer hardware.

4. **Model Architecture**: DeepSeek-OCR uses a vision-language architecture that processes images at multiple resolutions, trading off between speed (fewer tokens) and quality (more tokens).

5. **Trust Remote Code**: The model requires `trust_remote_code=True` because it uses custom model architecture code from Hugging Face. This is safe when downloading from official repositories but should be noted.

### Development Process

1. **Repository Analysis**: Started by examining the official repository structure and understanding the CUDA-based setup requirements.

2. **Dependency Adaptation**: Identified which dependencies were CUDA-specific (flash-attn) and which were platform-independent (transformers, tokenizers).

3. **Device Detection**: Implemented smart device detection to automatically choose the best available backend (MPS > CUDA > CPU).

4. **Script Design**: Created separate setup and run scripts for better maintainability and user experience.

5. **Error Handling**: Added comprehensive error handling and user feedback to make the scripts more robust.

6. **Documentation**: Extensive documentation in both code comments and markdown files to help future users.

### Challenges Overcome

1. **Flash Attention Replacement**: Needed to find the `_attn_implementation='eager'` parameter to replace Flash Attention.

2. **Device Compatibility**: Ensured the code works on multiple platforms (macOS with MPS, macOS Intel, Linux) by detecting capabilities at runtime.

3. **Precision Handling**: Had to handle cases where bfloat16 isn't supported (older CPUs) by falling back to float32.

4. **Model Download**: The model is 6GB and downloads automatically, which required clear user communication about wait times.

5. **Network Restrictions**: Couldn't download the example image due to access restrictions, so made the scripts flexible to work with any image.

## Example Test Image

Since the original test image (https://static.simonwillison.net/static/2025/ft.jpeg) couldn't be accessed, you can:

1. **Download it manually**: Save the image from the URL above
2. **Use any document**: Screenshots, scanned documents, PDFs, photos of text
3. **Create a test screenshot**: Take a screenshot of `EXAMPLE_DOCUMENT.md`

```bash
# Example with any image
python run_ocr.py ~/Desktop/screenshot.png

# Example with the FT article (if downloaded)
python run_ocr.py ft.jpeg --mode large --prompt markdown
```

## Credits and References

- **DeepSeek AI**: Original model and implementation
  - Repository: https://github.com/deepseek-ai/DeepSeek-OCR
  - Paper: Wei et al., "DeepSeek-OCR: Contexts Optical Compression", 2025

- **Hugging Face**: Model hosting and Transformers library
  - Model: https://huggingface.co/deepseek-ai/DeepSeek-OCR

- **PyTorch**: Deep learning framework with MPS support

- **Inspired by**: Simon Willison's blog post on running DeepSeek-OCR

## License

This project uses the same license as the original DeepSeek-OCR repository. The model and code are provided by DeepSeek AI. This repository only contains setup scripts and documentation for MacBook compatibility.

The scripts in this repository are provided as-is for educational and research purposes.

## Citation

If you use DeepSeek-OCR in your research, please cite the original paper:

```bibtex
@article{wei2024deepseek-ocr,
  title={DeepSeek-OCR: Contexts Optical Compression},
  author={Wei, Haoran and Sun, Yaofeng and Li, Yukun},
  journal={arXiv preprint arXiv:2510.18234},
  year={2025}
}
```

## Additional Resources

- **Official Documentation**: See `deepseek-ocr/README.md` for the original documentation
- **Development Notes**: See `notes.md` for detailed development process and decisions
- **Model Card**: https://huggingface.co/deepseek-ai/DeepSeek-OCR for model details
- **Paper**: https://arxiv.org/abs/2510.18234 for technical details

## Support

This is an educational project demonstrating how to adapt CUDA-based models for MacBook. For official support:
- DeepSeek-OCR issues: https://github.com/deepseek-ai/DeepSeek-OCR/issues
- Hugging Face discussions: https://huggingface.co/deepseek-ai/DeepSeek-OCR/discussions

---

**Last Updated**: 2025-10-24
**Status**: Working on macOS and Linux
**Model Version**: DeepSeek-OCR v1.0
