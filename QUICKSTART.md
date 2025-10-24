# DeepSeek-OCR Quick Start Guide

## TL;DR

```bash
# 1. Setup (one-time, ~5-10 minutes)
./setup.sh

# 2. Activate environment
source venv/bin/activate

# 3. Test installation
python test_setup.py

# 4. Run OCR on any image
python run_ocr.py your_image.jpg
```

## What This Does

DeepSeek-OCR converts images of documents into text. It can:
- Extract text from scanned documents
- Convert documents to markdown
- Parse tables and figures
- Handle multiple languages
- Preserve document structure

## Requirements

- MacBook (Apple Silicon or Intel) or Linux
- Python 3.9+
- 8GB+ RAM
- 10GB+ free disk space
- Internet connection (first run only)

## Three Simple Steps

### Step 1: Setup

```bash
./setup.sh
```

This installs everything you need. Takes about 5-10 minutes.

### Step 2: Get an Image

You need an image to test with. Options:
- Screenshot of a document (⌘+Shift+4 on Mac)
- Photo of a page from your phone
- Scanned document (PDF or image)
- Download from: https://static.simonwillison.net/static/2025/ft.jpeg

### Step 3: Run OCR

```bash
source venv/bin/activate
python run_ocr.py your_image.jpg
```

Results will be saved in the `output/` folder.

## Common Use Cases

### Convert a document to markdown
```bash
python run_ocr.py document.png --prompt markdown
```

### Extract text from a screenshot
```bash
python run_ocr.py screenshot.png --prompt ocr
```

### Parse a table or chart
```bash
python run_ocr.py chart.png --prompt figure
```

### Fast processing (lower quality)
```bash
python run_ocr.py image.jpg --mode small
```

### Best quality (slower)
```bash
python run_ocr.py image.jpg --mode large
```

## Expected Performance

- **Apple Silicon (M1/M2/M3)**: 1-3 minutes per image
- **Intel Mac**: 3-10 minutes per image
- **First run**: +5 minutes to download model (one-time)

## Troubleshooting

**Problem**: Scripts don't work
```bash
# Make them executable
chmod +x setup.sh run_ocr.py test_setup.py
```

**Problem**: Out of memory
```bash
# Use smaller mode
python run_ocr.py image.jpg --mode tiny
```

**Problem**: Too slow
```bash
# This is normal on CPU. Use smaller images or smaller modes.
python run_ocr.py image.jpg --mode small
```

## Need Help?

1. Read the full documentation: `README_DEEPSEEK_OCR.md`
2. Check development notes: `notes.md`
3. Run the test: `python test_setup.py`

## Example Workflow

```bash
# 1. Setup (one-time)
./setup.sh

# 2. Every time you want to use it
source venv/bin/activate

# 3. Run OCR
python run_ocr.py ~/Desktop/document.png

# 4. Check results
ls output/
cat output/*.txt  # or whatever file is created
```

That's it! You now have a powerful OCR system running on your MacBook.
