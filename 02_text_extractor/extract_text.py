#!/usr/bin/env python3
"""
Hebrew-Numeric Text Extractor
=============================

Extracts all Hebrew and numeric text from graph images.
Outputs simple text files with detected words and numbers.

Usage:
    python extract_text.py image.png
    python extract_text.py --batch ../01_graph_generator/generated_data/images/
    python extract_text.py --input-dir images/ --output-dir extracted_text/
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
import sys
import re

def try_easyocr_extraction(image_path):
    """Extract text using EasyOCR - English only for now"""
    try:
        import easyocr
        # Use English-only to avoid bidi dependency issues
        reader = easyocr.Reader(['en'], gpu=False)
        results = reader.readtext(str(image_path))
        
        extracted_items = []
        for (bbox, text, confidence) in results:
            if confidence > 0.3:  # Filter low confidence
                text = text.strip()
                if text and len(text) > 1:  # Skip single characters and empty
                    extracted_items.append({
                        'text': text,
                        'confidence': confidence,
                        'method': 'EasyOCR-English'
                    })
        
        return extracted_items
        
    except ImportError as e:
        print(f"  EasyOCR import error: {e}")
        return None
    except Exception as e:
        print(f"  EasyOCR error: {e}")
        return None

def try_tesseract_extraction(image_path):
    """Extract text using Tesseract"""
    try:
        import pytesseract
        from PIL import Image
        
        image = Image.open(image_path)
        
        # Try multiple configurations
        configs = [
            '--psm 6 -l heb+eng',  # Hebrew + English
            '--psm 8 -l heb+eng',  # Single word
            '--psm 7 -l heb+eng',  # Single text line
        ]
        
        extracted_items = []
        
        for config in configs:
            try:
                # Get detailed data
                data = pytesseract.image_to_data(image, config=config, 
                                               output_type=pytesseract.Output.DICT)
                
                for i in range(len(data['text'])):
                    text = data['text'][i].strip()
                    conf = float(data['conf'][i])
                    
                    if text and len(text) > 1 and conf > 30:  # Filter threshold
                        extracted_items.append({
                            'text': text,
                            'confidence': conf / 100.0,  # Normalize to 0-1
                            'method': 'Tesseract'
                        })
                
                if extracted_items:
                    break  # Use first successful config
                    
            except Exception:
                continue
        
        return extracted_items if extracted_items else None
        
    except ImportError as e:
        print(f"  Tesseract import error: {e}")
        return None
    except Exception as e:
        print(f"  Tesseract error: {e}")
        return None

def extract_text_from_image(image_path, output_txt_path=None):
    """Extract all text from a single image"""
    
    print(f"Extracting text from: {Path(image_path).name}")
    
    all_extractions = []
    
    # Try different OCR methods
    methods = [
        ("EasyOCR", try_easyocr_extraction),
        ("Tesseract", try_tesseract_extraction)
    ]
    
    success_count = 0
    
    for method_name, method_func in methods:
        results = method_func(image_path)
        if results:
            all_extractions.extend(results)
            success_count += 1
            print(f"  {method_name}: {len(results)} items")
        else:
            print(f"  {method_name}: no text found")
    
    if not all_extractions:
        print(f"  WARNING: No text extracted from {Path(image_path).name}")
        if output_txt_path:
            # Create empty file to indicate processing was attempted
            with open(output_txt_path, 'w', encoding='utf-8') as f:
                f.write("# No text detected\n")
        return []
    
    # Remove duplicates and sort by confidence
    seen_texts = set()
    unique_extractions = []
    
    for item in all_extractions:
        text = item['text'].lower().strip()
        if text not in seen_texts:
            seen_texts.add(text)
            unique_extractions.append(item)
    
    # Sort by confidence (highest first)
    unique_extractions.sort(key=lambda x: x['confidence'], reverse=True)
    
    print(f"  Total unique items: {len(unique_extractions)}")
    
    # Classify text types
    hebrew_items = []
    numeric_items = []
    mixed_items = []
    
    for item in unique_extractions:
        text = item['text']
        
        # Check if Hebrew
        has_hebrew = any('\u0590' <= char <= '\u05FF' for char in text)
        
        # Check if numeric
        has_numbers = bool(re.search(r'\d', text))
        
        # Check if mostly numeric (percentages, numbers with symbols)
        is_mostly_numeric = bool(re.match(r'^[\d.,%-]+$', text))
        
        if is_mostly_numeric:
            numeric_items.append(item)
        elif has_hebrew and has_numbers:
            mixed_items.append(item)
        elif has_hebrew:
            hebrew_items.append(item)
        else:
            # English or other
            mixed_items.append(item)
    
    print(f"  Hebrew: {len(hebrew_items)}")
    print(f"  Numeric: {len(numeric_items)}")
    print(f"  Mixed/Other: {len(mixed_items)}")
    
    # Save to text file if path provided
    if output_txt_path:
        save_extracted_text(unique_extractions, hebrew_items, numeric_items, 
                          mixed_items, output_txt_path, Path(image_path).name)
    
    return unique_extractions

def save_extracted_text(all_items, hebrew_items, numeric_items, mixed_items, 
                       output_path, source_image):
    """Save extracted text to organized text file"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f"# Extracted Text from: {source_image}\n")
        f.write(f"# Total items: {len(all_items)}\n")
        f.write(f"# Generated by Hebrew-Numeric Text Extractor\n\n")
        
        # Hebrew text section
        if hebrew_items:
            f.write("## Hebrew Text\n")
            for item in hebrew_items:
                f.write(f"{item['text']}\n")
            f.write("\n")
        
        # Numeric section
        if numeric_items:
            f.write("## Numbers\n")
            for item in numeric_items:
                f.write(f"{item['text']}\n")
            f.write("\n")
        
        # Mixed/Other section
        if mixed_items:
            f.write("## Mixed/Other Text\n")
            for item in mixed_items:
                f.write(f"{item['text']}\n")
            f.write("\n")
        
        # All items with confidence (for debugging)
        f.write("## All Items (with confidence)\n")
        for item in all_items:
            f.write(f"{item['text']} ({item['confidence']:.3f}, {item['method']})\n")

def process_single_image(image_path, output_dir=None):
    """Process a single image file"""
    
    image_path = Path(image_path)
    
    if not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        return False
    
    # Determine output path
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_txt_path = output_dir / f"{image_path.stem}_extracted.txt"
    else:
        output_txt_path = image_path.parent / f"{image_path.stem}_extracted.txt"
    
    # Extract text
    try:
        extractions = extract_text_from_image(image_path, output_txt_path)
        print(f"  Saved: {output_txt_path}")
        return True
    except Exception as e:
        print(f"Error processing {image_path.name}: {e}")
        return False

def process_batch(input_dir, output_dir=None):
    """Process all images in a directory"""
    
    input_dir = Path(input_dir)
    
    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}")
        return
    
    # Find image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(input_dir.glob(f"*{ext}"))
        image_files.extend(input_dir.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No image files found in: {input_dir}")
        return
    
    print(f"Found {len(image_files)} image files")
    print("=" * 50)
    
    success_count = 0
    
    for i, image_file in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")
        
        if process_single_image(image_file, output_dir):
            success_count += 1
    
    print("=" * 50)
    print(f"Batch processing completed!")
    print(f"Successfully processed: {success_count}/{len(image_files)} images")
    
    if output_dir:
        print(f"Text files saved in: {Path(output_dir)}")

def main():
    """Main function with argument parsing"""
    
    parser = argparse.ArgumentParser(description='Hebrew-Numeric Text Extractor')
    parser.add_argument('input', nargs='?', help='Input image file or directory')
    parser.add_argument('--batch', metavar='DIR', 
                       help='Process all images in directory')
    parser.add_argument('--input-dir', metavar='DIR',
                       help='Input directory (same as --batch)')
    parser.add_argument('--output-dir', metavar='DIR',
                       help='Output directory for text files')
    
    args = parser.parse_args()
    
    print("Hebrew-Numeric Text Extractor")
    print("=" * 35)
    
    # Check which mode to use
    if args.batch or args.input_dir:
        # Batch processing mode
        input_directory = args.batch or args.input_dir
        process_batch(input_directory, args.output_dir)
        
    elif args.input:
        # Single file mode
        process_single_image(args.input, args.output_dir)
        
    else:
        # Interactive mode - ask user
        print("No input specified. Choose mode:")
        print("1. Process single image")
        print("2. Process directory (batch)")
        
        try:
            choice = input("Enter choice (1/2): ").strip()
            
            if choice == '1':
                image_path = input("Enter image path: ").strip()
                output_dir = input("Enter output directory (optional): ").strip() or None
                process_single_image(image_path, output_dir)
                
            elif choice == '2':
                input_dir = input("Enter input directory: ").strip()
                output_dir = input("Enter output directory (optional): ").strip() or None
                process_batch(input_dir, output_dir)
                
            else:
                print("Invalid choice")
                return 1
                
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled by user")
            return 1
    
    print(f"\nNext step: Run graph descriptor to match text with data")
    return 0

if __name__ == "__main__":
    sys.exit(main())
