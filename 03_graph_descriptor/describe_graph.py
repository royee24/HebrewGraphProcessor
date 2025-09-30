#!/usr/bin/env python3
"""
Graph Descriptor
===============

Takes extracted text and numbers from images and creates a structured CSV
that describes the graph data. Should match ground truth (allowing for order differences).

Usage:
    python describe_graph.py extracted_text.txt
    python describe_graph.py --batch ../02_text_extractor/extracted_text/
    python describe_graph.py --compare-ground-truth ../01_graph_generator/generated_data/ground_truth/
"""

import re
import pandas as pd
import argparse
from pathlib import Path
import json
import sys
from typing import List, Dict, Tuple, Optional

class GraphDescriptor:
    """Analyzes extracted text to reconstruct graph data structure"""
    
    def __init__(self):
        # Hebrew months for date recognition
        self.hebrew_months = [
            'ינואר', 'פברואר', 'מרץ', 'אפריל', 'מאי', 'יוני',
            'יולי', 'אוגוסט', 'ספטמבר', 'אוקטובר', 'נובמבר', 'דצמבר'
        ]
        
        # Common Hebrew terms that indicate categories
        self.hebrew_categories = {
            'cities': ['אביב', 'ירושלים', 'חיפה', 'שבע', 'אשדוד', 'נתניה'],
            'departments': ['מכירות', 'שיווק', 'פיתוח', 'תמיכה', 'כספים', 'אנוש'],
            'products': ['תפוחים', 'בננות', 'תפוזים', 'ענבים', 'אבטיח', 'מלון'],
            'general': ['חינוך', 'בריאות', 'תחבורה', 'תרבות', 'ספורט', 'טכנולוגיה']
        }
        
    def load_extracted_text(self, txt_path: str) -> Dict:
        """Load and parse extracted text file"""
        
        txt_path = Path(txt_path)
        if not txt_path.exists():
            raise FileNotFoundError(f"Text file not found: {txt_path}")
        
        with open(txt_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Parse sections
        hebrew_text = []
        numbers = []
        mixed_other = []
        all_items = []
        
        current_section = None
        
        for line in content.split('\n'):
            line = line.strip()
            
            if line.startswith('# Extracted Text from:'):
                source_image = line.split(':', 1)[1].strip()
            elif line.startswith('## Hebrew Text'):
                current_section = 'hebrew'
            elif line.startswith('## Numbers'):
                current_section = 'numbers'
            elif line.startswith('## Mixed/Other'):
                current_section = 'mixed'
            elif line.startswith('## All Items'):
                current_section = 'all'
            elif line.startswith('#') or not line:
                continue
            else:
                # Process content line
                if current_section == 'hebrew':
                    hebrew_text.append(line)
                elif current_section == 'numbers':
                    numbers.append(line)
                elif current_section == 'mixed':
                    mixed_other.append(line)
                elif current_section == 'all':
                    # Parse confidence info: "text (0.XXX, Method)"
                    match = re.match(r'^(.+?)\s*\(([0-9.]+),\s*(.+?)\)$', line)
                    if match:
                        text, confidence, method = match.groups()
                        all_items.append({
                            'text': text.strip(),
                            'confidence': float(confidence),
                            'method': method.strip()
                        })
        
        return {
            'source_image': source_image if 'source_image' in locals() else txt_path.stem,
            'hebrew_text': hebrew_text,
            'numbers': numbers,
            'mixed_other': mixed_other,
            'all_items': all_items
        }
    
    def identify_chart_type(self, extracted_data: Dict) -> str:
        """Identify the type of chart based on extracted elements"""
        
        numbers = extracted_data['numbers']
        all_text = extracted_data['hebrew_text'] + extracted_data['mixed_other']
        
        # Look for percentage signs (common in pie charts)
        percentage_count = sum(1 for num in numbers if '%' in num)
        
        # Look for chart type indicators in image name
        source_image = extracted_data['source_image'].lower()
        
        if 'pie' in source_image or percentage_count >= 2:
            return 'pie'
        elif 'bar' in source_image or 'horizontal' in source_image:
            return 'horizontal_bar' if 'horizontal' in source_image else 'bar'
        elif 'line' in source_image:
            return 'line'
        else:
            # Heuristic based on data structure
            if percentage_count >= 2:
                return 'pie'
            elif len(numbers) > len(all_text):
                return 'bar'  # Likely bar chart if more numbers than labels
            else:
                return 'line'  # Default assumption
    
    def extract_numeric_values(self, numbers: List[str]) -> List[float]:
        """Extract numeric values from number strings"""
        
        values = []
        
        for num_str in numbers:
            # Clean up number string
            cleaned = re.sub(r'[^\d.,%-]', '', num_str)
            
            # Remove percentage sign for processing
            is_percentage = '%' in cleaned
            cleaned = cleaned.replace('%', '')
            
            # Handle different number formats
            try:
                # Handle comma as thousands separator or decimal point
                if ',' in cleaned and '.' in cleaned:
                    # Both comma and dot - assume comma is thousands separator
                    cleaned = cleaned.replace(',', '')
                elif ',' in cleaned:
                    # Only comma - could be decimal or thousands
                    parts = cleaned.split(',')
                    if len(parts) == 2 and len(parts[1]) <= 2:
                        # Likely decimal point
                        cleaned = cleaned.replace(',', '.')
                    else:
                        # Likely thousands separator
                        cleaned = cleaned.replace(',', '')
                
                value = float(cleaned)
                values.append(value)
                
            except ValueError:
                # Skip invalid numbers
                continue
        
        return values
    
    def match_labels_to_values(self, hebrew_text: List[str], values: List[float]) -> List[Dict]:
        """Match Hebrew labels to numeric values"""
        
        matched_data = []
        
        # Simple approach: pair labels with values in order
        # More sophisticated matching could be implemented based on position, confidence, etc.
        
        min_length = min(len(hebrew_text), len(values))
        
        for i in range(min_length):
            matched_data.append({
                'label': hebrew_text[i],
                'value': values[i]
            })
        
        # Handle remaining labels (assign average value or 0)
        if len(hebrew_text) > len(values):
            avg_value = sum(values) / len(values) if values else 0
            for i in range(min_length, len(hebrew_text)):
                matched_data.append({
                    'label': hebrew_text[i],
                    'value': avg_value
                })
        
        # Handle remaining values (assign generic labels)
        elif len(values) > len(hebrew_text):
            for i in range(min_length, len(values)):
                matched_data.append({
                    'label': f'פריט {i+1}',  # "Item N" in Hebrew
                    'value': values[i]
                })
        
        return matched_data
    
    def identify_title_and_labels(self, extracted_data: Dict) -> Dict[str, str]:
        """Identify title and axis labels from extracted text"""
        
        all_items = extracted_data['all_items']
        mixed_other = extracted_data['mixed_other']
        
        # Look for title (usually longest text or contains common title words)
        title_candidates = []
        
        for item in all_items:
            text = item['text']
            # Title heuristics: longer text, contains common words
            if (len(text) > 15 or 
                any(word in text for word in ['מכירות', 'תקציב', 'אוכלוסיה', 'ביצועים', 'התפלגות'])):
                title_candidates.append(text)
        
        title = title_candidates[0] if title_candidates else 'תרשים'
        
        # Common axis labels
        x_label = 'קטגוריה'
        y_label = 'ערך'
        
        return {
            'title': title,
            'x_label': x_label,
            'y_label': y_label
        }
    
    def describe_graph(self, txt_path: str) -> Dict:
        """Main function to describe a graph from extracted text"""
        
        print(f"Describing graph from: {Path(txt_path).name}")
        
        # Load extracted text
        extracted_data = self.load_extracted_text(txt_path)
        
        # Identify chart type
        chart_type = self.identify_chart_type(extracted_data)
        print(f"  Detected chart type: {chart_type}")
        
        # Extract numeric values
        values = self.extract_numeric_values(extracted_data['numbers'])
        print(f"  Found {len(values)} numeric values")
        
        # Get Hebrew labels
        labels = extracted_data['hebrew_text']
        print(f"  Found {len(labels)} Hebrew labels")
        
        # Match labels to values
        matched_data = self.match_labels_to_values(labels, values)
        print(f"  Matched {len(matched_data)} label-value pairs")
        
        # Identify title and labels
        metadata = self.identify_title_and_labels(extracted_data)
        
        return {
            'source_text_file': str(txt_path),
            'source_image': extracted_data['source_image'],
            'chart_type': chart_type,
            'title': metadata['title'],
            'x_label': metadata['x_label'],
            'y_label': metadata['y_label'],
            'data': matched_data,
            'total_items': len(matched_data),
            'raw_extracted': extracted_data
        }
    
    def save_description_csv(self, description: Dict, output_path: str):
        """Save graph description as CSV"""
        
        # Create DataFrame from matched data
        df = pd.DataFrame(description['data'])
        
        # Add metadata as comment in CSV
        output_path = Path(output_path)
        
        with open(output_path, 'w', encoding='utf-8-sig') as f:
            f.write(f"# Graph Description\n")
            f.write(f"# Source: {description['source_image']}\n")
            f.write(f"# Chart Type: {description['chart_type']}\n")
            f.write(f"# Title: {description['title']}\n")
            f.write(f"# Generated by Graph Descriptor\n")
            f.write(f"\n")
        
        # Append DataFrame
        df.to_csv(output_path, mode='a', index=False, encoding='utf-8-sig')
        
        print(f"  Saved description: {output_path}")
    
    def compare_with_ground_truth(self, description: Dict, ground_truth_dir: str) -> Dict:
        """Compare description with ground truth data"""
        
        source_image = description['source_image']
        
        # Find corresponding ground truth file
        gt_dir = Path(ground_truth_dir)
        
        # Look for CSV file with similar name
        possible_names = [
            source_image.replace('.png', '.csv'),
            source_image.replace('_extracted', ''),
        ]
        
        gt_csv_path = None
        for name in possible_names:
            potential_path = gt_dir / name
            if potential_path.exists():
                gt_csv_path = potential_path
                break
        
        if not gt_csv_path:
            # Try pattern matching
            image_base = source_image.split('_')[0:3]  # Get first few parts
            for csv_file in gt_dir.glob("*.csv"):
                if any(part in csv_file.name for part in image_base):
                    gt_csv_path = csv_file
                    break
        
        if not gt_csv_path:
            return {
                'ground_truth_found': False,
                'message': f'No ground truth found for {source_image}'
            }
        
        # Load ground truth
        try:
            gt_df = pd.read_csv(gt_csv_path, encoding='utf-8-sig')
            desc_df = pd.DataFrame(description['data'])
            
            # Compare basic metrics
            gt_count = len(gt_df)
            desc_count = len(desc_df)
            
            # Calculate label similarity (basic)
            gt_labels = set(gt_df['label'].astype(str))
            desc_labels = set(desc_df['label'].astype(str))
            
            label_intersection = gt_labels.intersection(desc_labels)
            label_similarity = len(label_intersection) / max(len(gt_labels), len(desc_labels))
            
            # Calculate value similarity (if same count)
            value_similarity = 0
            if gt_count == desc_count:
                gt_values = sorted(gt_df['value'].tolist())
                desc_values = sorted(desc_df['value'].tolist())
                
                total_diff = sum(abs(gt - desc) for gt, desc in zip(gt_values, desc_values))
                avg_value = sum(gt_values) / len(gt_values)
                value_similarity = max(0, 1 - (total_diff / (avg_value * len(gt_values))))
            
            return {
                'ground_truth_found': True,
                'ground_truth_file': str(gt_csv_path),
                'item_count_match': gt_count == desc_count,
                'ground_truth_count': gt_count,
                'description_count': desc_count,
                'label_similarity': label_similarity,
                'value_similarity': value_similarity,
                'overall_score': (label_similarity + value_similarity) / 2
            }
            
        except Exception as e:
            return {
                'ground_truth_found': True,
                'error': f'Error comparing with ground truth: {e}'
            }

def process_single_text_file(txt_path: str, output_dir: str = None, 
                           ground_truth_dir: str = None) -> Dict:
    """Process a single extracted text file"""
    
    descriptor = GraphDescriptor()
    
    try:
        # Describe the graph
        description = descriptor.describe_graph(txt_path)
        
        # Determine output path
        txt_path = Path(txt_path)
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / f"{txt_path.stem}_description.csv"
        else:
            csv_path = txt_path.parent / f"{txt_path.stem}_description.csv"
        
        # Save description
        descriptor.save_description_csv(description, csv_path)
        
        # Compare with ground truth if provided
        comparison = None
        if ground_truth_dir:
            comparison = descriptor.compare_with_ground_truth(description, ground_truth_dir)
            
            if comparison['ground_truth_found']:
                if 'overall_score' in comparison:
                    print(f"  Ground truth comparison score: {comparison['overall_score']:.3f}")
                    print(f"     Label similarity: {comparison['label_similarity']:.3f}")
                    print(f"     Value similarity: {comparison['value_similarity']:.3f}")
                else:
                    print(f"  WARNING: {comparison.get('message', 'Comparison error')}")
            else:
                print(f"  WARNING: {comparison['message']}")
        
        return {
            'success': True,
            'description': description,
            'comparison': comparison,
            'output_file': str(csv_path)
        }
        
    except Exception as e:
        print(f"  Error: {e}")
        return {'success': False, 'error': str(e)}

def process_batch(input_dir: str, output_dir: str = None, 
                 ground_truth_dir: str = None):
    """Process all extracted text files in a directory"""
    
    input_dir = Path(input_dir)
    
    # Find text files
    text_files = list(input_dir.glob("*_extracted.txt"))
    
    if not text_files:
        print(f"No extracted text files found in: {input_dir}")
        return
    
    print(f"Found {len(text_files)} text files")
    print("=" * 50)
    
    results = []
    success_count = 0
    
    for i, txt_file in enumerate(text_files, 1):
        print(f"\n[{i}/{len(text_files)}] Processing: {txt_file.name}")
        
        result = process_single_text_file(txt_file, output_dir, ground_truth_dir)
        results.append(result)
        
        if result['success']:
            success_count += 1
    
    print("=" * 50)
    print(f"Batch processing completed!")
    print(f"Successfully processed: {success_count}/{len(text_files)} files")
    
    # Summary of comparisons if ground truth provided
    if ground_truth_dir:
        comparisons = [r['comparison'] for r in results if r.get('comparison')]
        valid_comparisons = [c for c in comparisons if c and c.get('overall_score')]
        
        if valid_comparisons:
            avg_score = sum(c['overall_score'] for c in valid_comparisons) / len(valid_comparisons)
            print(f"Average ground truth comparison score: {avg_score:.3f}")

def main():
    """Main function with argument parsing"""
    
    parser = argparse.ArgumentParser(description='Graph Descriptor')
    parser.add_argument('input', nargs='?', help='Input extracted text file')
    parser.add_argument('--batch', metavar='DIR', 
                       help='Process all text files in directory')
    parser.add_argument('--output-dir', metavar='DIR',
                       help='Output directory for description CSV files')
    parser.add_argument('--compare-ground-truth', metavar='DIR',
                       help='Compare with ground truth CSV files in directory')
    
    args = parser.parse_args()
    
    print("Graph Descriptor")
    print("=" * 20)
    
    if args.batch:
        # Batch processing
        process_batch(args.batch, args.output_dir, args.compare_ground_truth)
        
    elif args.input:
        # Single file processing
        process_single_text_file(args.input, args.output_dir, args.compare_ground_truth)
        
    else:
        # Interactive mode
        print("No input specified. Choose mode:")
        print("1. Process single text file")
        print("2. Process directory (batch)")
        
        try:
            choice = input("Enter choice (1/2): ").strip()
            
            if choice == '1':
                txt_path = input("Enter text file path: ").strip()
                output_dir = input("Enter output directory (optional): ").strip() or None
                gt_dir = input("Enter ground truth directory (optional): ").strip() or None
                process_single_text_file(txt_path, output_dir, gt_dir)
                
            elif choice == '2':
                input_dir = input("Enter input directory: ").strip()
                output_dir = input("Enter output directory (optional): ").strip() or None
                gt_dir = input("Enter ground truth directory (optional): ").strip() or None
                process_batch(input_dir, output_dir, gt_dir)
                
            else:
                print("Invalid choice")
                return 1
                
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled by user")
            return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
