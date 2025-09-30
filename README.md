# Hebrew Graph Processing System

A complete pipeline for processing Hebrew graphs with OCR text extraction and data analysis.

## 🎯 Project Overview

This system takes images of graphs with Hebrew labels and converts them to structured CSV data through a 3-module architecture:

### ✅ Module 1: Hebrew Graph Generator
- **Status**: Fully working
- **Purpose**: Generate synthetic Hebrew graphs for training/testing
- **Features**:
  - Multiple chart types (bar, pie, line, scatter, etc.)
  - Proper Hebrew RTL text rendering
  - Configurable fonts and sizes
  - Automatic ground truth generation (CSV + JSON)

### 🔄 Module 2: Text Extractor
- **Status**: In development (OCR setup)
- **Purpose**: Extract Hebrew and numeric text from graph images
- **Features**:
  - EasyOCR integration with Hebrew support
  - Tesseract OCR fallback
  - Multiple OCR method comparison

### ✅ Module 3: Graph Descriptor
- **Status**: Ready for use
- **Purpose**: Convert extracted text to structured data
- **Features**:
  - Text processing and label-value matching
  - CSV output generation
  - Ground truth comparison and accuracy metrics

## 🏗️ Architecture

```
01_graph_generator/     # Hebrew graph generation with ground truth
02_text_extractor/      # OCR text extraction (Hebrew + English)
03_graph_descriptor/    # Text processing and CSV generation
run_pipeline.py         # Master pipeline orchestration
```

## 🚀 Quick Start

### 1. Generate Hebrew Graphs
```bash
python 01_graph_generator/hebrew_graph_generator.py --count 5 --font-size 16
```

### 2. Extract Text (when OCR is set up)
```bash
python 02_text_extractor/extract_text.py --batch generated_data/images/
```

### 3. Generate Final CSV
```bash
python 03_graph_descriptor/describe_graph.py --input extracted_text/ --output results/
```

### 4. Run Complete Pipeline
```bash
python run_pipeline.py --full-pipeline --count 10
```

## 📋 Requirements

```
matplotlib>=3.5.0
pillow>=8.0.0
python-bidi==0.4.2
arabic-reshaper>=2.1.0
easyocr>=1.7.0
pytesseract>=0.3.10
opencv-python>=4.5.0
pandas>=1.3.0
numpy>=1.21.0
```

## 🎨 Sample Output

The system generates:
- **Hebrew graphs** with proper RTL text
- **Ground truth CSV** with exact label-value pairs
- **Extracted text files** from OCR processing
- **Final CSV** matching ground truth format

## 🔧 Current Status

- **Graph Generation**: Production ready ✅
- **OCR Text Extraction**: Dependency setup in progress 🔄
- **Data Processing**: Production ready ✅

## 🤝 Contributing

The core Hebrew graph generation system is stable and working. OCR integration is the main area for contribution.

## 📄 License

MIT License