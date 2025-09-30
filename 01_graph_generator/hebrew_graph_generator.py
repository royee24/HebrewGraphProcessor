#!/usr/bin/env python3
"""
Hebrew Graph Generator with Ground Truth Data
============================================

Generates random Hebrew graphs with corresponding ground truth CSV files.
Designed to create hundreds/thousands of training samples.

Usage:
    python hebrew_graph_generator.py --count 100
    python hebrew_graph_generator.py --count 50 --font-size 12
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import argparse
from pathlib import Path
import json
from datetime import datetime

# Configure matplotlib for Hebrew support
plt.rcParams['font.size'] = 14
plt.rcParams['axes.unicode_minus'] = False

def fix_hebrew_rtl(text):
    """Fix Hebrew text for proper RTL display"""
    try:
        from bidi.algorithm import get_display
        return get_display(text)
    except ImportError:
        # Fallback RTL handling
        if any('\u0590' <= char <= '\u05FF' for char in text):
            words = text.split(' ')
            reversed_words = []
            for word in words:
                if any('\u0590' <= char <= '\u05FF' for char in word):
                    reversed_words.append(word[::-1])
                else:
                    reversed_words.append(word)
            return ' '.join(reversed_words[::-1])
        return text

class HebrewGraphDataGenerator:
    """Generate Hebrew graphs with ground truth data for training"""
    
    def __init__(self, output_dir="generated_data", font_size=14):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.ground_truth_dir = self.output_dir / "ground_truth"
        
        # Create directories
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.ground_truth_dir.mkdir(parents=True, exist_ok=True)
        
        self.font_size = font_size
        
        # Hebrew vocabulary
        self.hebrew_months = [
            'ינואר', 'פברואר', 'מרץ', 'אפריל', 'מאי', 'יוני',
            'יולי', 'אוגוסט', 'ספטמבר', 'אוקטובר', 'נובמבר', 'דצמבר'
        ]
        
        self.hebrew_cities = [
            'תל אביב', 'ירושלים', 'חיפה', 'באר שבע', 'אשדוד', 'נתניה', 
            'פתח תקווה', 'ראשון לציון', 'חולון', 'בת ים', 'רמת גן', 'בני ברק'
        ]
        
        self.hebrew_departments = [
            'מכירות', 'שיווק', 'פיתוח', 'תמיכה', 'כספים', 'משאבי אנוש',
            'ייצור', 'לוגיסטיקה', 'מחקר', 'איכות', 'רכש', 'תפעול'
        ]
        
        self.hebrew_products = [
            'תפוחים', 'בננות', 'תפוזים', 'ענבים', 'אבטיח', 'מלון',
            'אפרסקים', 'שזיפים', 'רימונים', 'תמרים', 'קיווי', 'מנגו'
        ]
        
        self.hebrew_categories = [
            'חינוך', 'בריאות', 'תחבורה', 'תרבות', 'ספורט', 'טכנולוgiה',
            'מזון', 'ביגוד', 'דיור', 'תיירות', 'אנרגיה', 'סביבה'
        ]
        
        self.chart_types = ['pie', 'bar', 'line', 'horizontal_bar']
        
        print(f"Hebrew Graph Generator initialized")
        print(f"Output directory: {self.output_dir}")
        print(f"Font size: {self.font_size}")
    
    def get_rtl_text(self, text):
        """Apply RTL fix to Hebrew text"""
        return fix_hebrew_rtl(text)
    
    def generate_chart_data(self, chart_type, item_count=None):
        """Generate random data for a chart type"""
        
        if item_count is None:
            item_count = random.randint(4, 8)
        
        # Choose random category and items
        category_choice = random.choice(['months', 'cities', 'departments', 'products', 'categories'])
        
        if category_choice == 'months':
            items = random.sample(self.hebrew_months, min(item_count, len(self.hebrew_months)))
            title = random.choice(['מכירות חודשיות', 'ביצועים חודשיים', 'נתונים חודשיים'])
            y_label = random.choice(['מכירות', 'כמות', 'ערך'])
        elif category_choice == 'cities':
            items = random.sample(self.hebrew_cities, min(item_count, len(self.hebrew_cities)))
            title = random.choice(['אוכלוסיה בערים', 'מכירות לפי עיר', 'התפלגות גיאוגרפית'])
            y_label = random.choice(['אוכלוסיה', 'מכירות', 'כמות'])
        elif category_choice == 'departments':
            items = random.sample(self.hebrew_departments, min(item_count, len(self.hebrew_departments)))
            title = random.choice(['תקציב מחלקתי', 'ביצועי מחלקות', 'חלוקת משאבים'])
            y_label = random.choice(['תקציב', 'ביצועים', 'משאבים'])
        elif category_choice == 'products':
            items = random.sample(self.hebrew_products, min(item_count, len(self.hebrew_products)))
            title = random.choice(['מכירות מוצרים', 'פופולריות מוצרים', 'מלאי מוצרים'])
            y_label = random.choice(['מכירות', 'פופולריות', 'מלאי'])
        else:  # categories
            items = random.sample(self.hebrew_categories, min(item_count, len(self.hebrew_categories)))
            title = random.choice(['התפלגות קטגוריות', 'השקעות לפי תחום', 'פיצול תקציבי'])
            y_label = random.choice(['השקעה', 'תקציב', 'ערך'])
        
        # Generate random values
        if chart_type == 'pie':
            values = [random.randint(5, 50) for _ in range(len(items))]
        else:
            values = [random.randint(10, 200) for _ in range(len(items))]
        
        return {
            'items': items,
            'values': values,
            'title': title,
            'x_label': 'קטגוריה',
            'y_label': y_label,
            'category': category_choice,
            'chart_type': chart_type
        }
    
    def create_pie_chart(self, data, filename_base):
        """Create pie chart with ground truth"""
        
        items = [self.get_rtl_text(item) for item in data['items']]
        values = data['values']
        title = self.get_rtl_text(data['title'])
        
        fig, ax = plt.subplots(figsize=(10, 8))
        plt.rcParams.update({'font.size': self.font_size})
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(items)))
        wedges, texts, autotexts = ax.pie(values, labels=items, colors=colors,
                                         autopct='%1.1f%%', startangle=90)
        
        # Style text
        for text in texts:
            text.set_fontsize(self.font_size)
            text.set_fontweight('bold')
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(self.font_size - 2)
        
        ax.set_title(title, fontsize=self.font_size + 4, fontweight='bold', pad=20)
        
        # Save image
        image_path = self.images_dir / f"{filename_base}.png"
        plt.tight_layout()
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(image_path)
    
    def create_bar_chart(self, data, filename_base):
        """Create bar chart with ground truth"""
        
        items = [self.get_rtl_text(item) for item in data['items']]
        values = data['values']
        title = self.get_rtl_text(data['title'])
        y_label = self.get_rtl_text(data['y_label'])
        
        fig, ax = plt.subplots(figsize=(12, 8))
        plt.rcParams.update({'font.size': self.font_size})
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(items)))
        bars = ax.bar(range(len(items)), values, color=colors)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.01,
                   f'{value}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(items, rotation=45, ha='right', fontsize=self.font_size)
        ax.set_ylabel(y_label, fontsize=self.font_size, fontweight='bold')
        ax.set_title(title, fontsize=self.font_size + 4, fontweight='bold', pad=20)
        
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
        
        # Save image
        image_path = self.images_dir / f"{filename_base}.png"
        plt.tight_layout()
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(image_path)
    
    def create_line_chart(self, data, filename_base):
        """Create line chart with ground truth"""
        
        items = [self.get_rtl_text(item) for item in data['items']]
        values = data['values']
        title = self.get_rtl_text(data['title'])
        y_label = self.get_rtl_text(data['y_label'])
        
        fig, ax = plt.subplots(figsize=(14, 8))
        plt.rcParams.update({'font.size': self.font_size})
        
        ax.plot(range(len(items)), values, marker='o', linewidth=3, 
                markersize=8, color='#E74C3C', markerfacecolor='white',
                markeredgewidth=2, markeredgecolor='#E74C3C')
        
        # Add value labels
        for i, value in enumerate(values):
            ax.annotate(f'{value}', (i, value), textcoords="offset points",
                       xytext=(0,15), ha='center', fontweight='bold')
        
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(items, rotation=45, ha='right', fontsize=self.font_size)
        ax.set_xlabel(self.get_rtl_text(data['x_label']), fontsize=self.font_size, fontweight='bold')
        ax.set_ylabel(y_label, fontsize=self.font_size, fontweight='bold')
        ax.set_title(title, fontsize=self.font_size + 4, fontweight='bold', pad=20)
        
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        
        # Save image
        image_path = self.images_dir / f"{filename_base}.png"
        plt.tight_layout()
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(image_path)
    
    def create_horizontal_bar_chart(self, data, filename_base):
        """Create horizontal bar chart with ground truth"""
        
        items = [self.get_rtl_text(item) for item in data['items']]
        values = data['values']
        title = self.get_rtl_text(data['title'])
        x_label = self.get_rtl_text(data['y_label'])  # x and y swapped for horizontal
        
        fig, ax = plt.subplots(figsize=(10, 8))
        plt.rcParams.update({'font.size': self.font_size})
        
        colors = plt.cm.plasma(np.linspace(0, 1, len(items)))
        bars = ax.barh(range(len(items)), values, color=colors)
        
        # Add value labels
        for bar, value in zip(bars, values):
            width = bar.get_width()
            ax.text(width + max(values) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{value}', ha='left', va='center', fontweight='bold')
        
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels(items, fontsize=self.font_size)
        ax.set_xlabel(x_label, fontsize=self.font_size, fontweight='bold')
        ax.set_title(title, fontsize=self.font_size + 4, fontweight='bold', pad=20)
        
        # Save image
        image_path = self.images_dir / f"{filename_base}.png"
        plt.tight_layout()
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(image_path)
    
    def save_ground_truth(self, data, filename_base):
        """Save ground truth data as CSV"""
        
        # Create DataFrame with original Hebrew text (not RTL-fixed)
        df = pd.DataFrame({
            'label': data['items'],
            'value': data['values']
        })
        
        # Add metadata
        metadata = {
            'title': data['title'],
            'chart_type': data['chart_type'],
            'x_label': data['x_label'],
            'y_label': data['y_label'],
            'category': data['category'],
            'total_items': len(data['items']),
            'total_value': sum(data['values']),
            'font_size': self.font_size
        }
        
        # Save main data CSV
        csv_path = self.ground_truth_dir / f"{filename_base}.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        # Save metadata JSON
        json_path = self.ground_truth_dir / f"{filename_base}_metadata.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        return str(csv_path), str(json_path)
    
    def generate_single_chart(self, chart_id):
        """Generate a single chart with ground truth"""
        
        # Choose random chart type
        chart_type = random.choice(self.chart_types)
        
        # Generate data
        data = self.generate_chart_data(chart_type)
        
        # Create filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_base = f"hebrew_graph_{chart_id:04d}_{chart_type}_{timestamp}"
        
        # Create chart
        if chart_type == 'pie':
            image_path = self.create_pie_chart(data, filename_base)
        elif chart_type == 'bar':
            image_path = self.create_bar_chart(data, filename_base)
        elif chart_type == 'line':
            image_path = self.create_line_chart(data, filename_base)
        elif chart_type == 'horizontal_bar':
            image_path = self.create_horizontal_bar_chart(data, filename_base)
        
        # Save ground truth
        csv_path, json_path = self.save_ground_truth(data, filename_base)
        
        return {
            'chart_id': chart_id,
            'chart_type': chart_type,
            'image_path': image_path,
            'csv_path': csv_path,
            'json_path': json_path,
            'title': data['title'],
            'item_count': len(data['items'])
        }
    
    def generate_batch(self, count):
        """Generate a batch of Hebrew charts with ground truth"""
        
        print(f"Generating {count} Hebrew charts...")
        print("=" * 50)
        
        results = []
        
        for i in range(count):
            try:
                result = self.generate_single_chart(i + 1)
                results.append(result)
                
                if (i + 1) % 10 == 0 or i == count - 1:
                    print(f"Generated {i + 1}/{count} charts")
                    
            except Exception as e:
                print(f"Error generating chart {i + 1}: {e}")
                continue
        
        # Save batch summary
        summary_df = pd.DataFrame(results)
        summary_path = self.output_dir / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
        
        print("=" * 50)
        print(f"Batch generation completed!")
        print(f"Successfully generated: {len(results)}/{count} charts")
        print(f"Images saved in: {self.images_dir}")
        print(f"Ground truth saved in: {self.ground_truth_dir}")
        print(f"Batch summary: {summary_path}")
        
        # Print distribution
        chart_types = summary_df['chart_type'].value_counts()
        print(f"\nChart type distribution:")
        for chart_type, count in chart_types.items():
            print(f"   {chart_type}: {count}")
        
        return results

def main():
    """Main function with argument parsing"""
    
    parser = argparse.ArgumentParser(description='Hebrew Graph Generator with Ground Truth')
    parser.add_argument('--count', type=int, default=10, 
                       help='Number of graphs to generate (default: 10)')
    parser.add_argument('--font-size', type=int, default=14,
                       help='Font size for text (default: 14)')
    parser.add_argument('--output-dir', default='generated_data',
                       help='Output directory (default: generated_data)')
    
    args = parser.parse_args()
    
    print("Hebrew Graph Generator with Ground Truth")
    print("=" * 45)
    print(f"Count: {args.count}")
    print(f"Font size: {args.font_size}")
    print(f"Output directory: {args.output_dir}")
    
    try:
        # Create generator
        generator = HebrewGraphDataGenerator(
            output_dir=args.output_dir,
            font_size=args.font_size
        )
        
        # Generate batch
        results = generator.generate_batch(args.count)
        
        print(f"\nGeneration completed successfully!")
        print(f"Next steps:")
        print(f"   1. Run text extractor: python 02_text_extractor/extract_text.py")
        print(f"   2. Run graph descriptor: python 03_graph_descriptor/describe_graph.py")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())
