#!/usr/bin/env python3
"""
Hebrew Graph Processing Pipeline
===============================

Master script to run the complete Hebrew graph processing pipeline:
1. Generate Hebrew graphs with ground truth
2. Extract text and numbers from images  
3. Describe graphs from extracted text
4. Compare results with ground truth

Usage:
    python run_pipeline.py --generate 50
    python run_pipeline.py --generate 100 --extract --describe --compare
    python run_pipeline.py --full-pipeline 25 --font-size 16
"""

import argparse
import subprocess
import sys
from pathlib import Path
import time
import json

class HebrewGraphPipeline:
    """Master pipeline coordinator"""
    
    def __init__(self, base_dir="pipeline_data", font_size=14):
        self.base_dir = Path(base_dir)
        self.font_size = font_size
        
        # Pipeline directories
        self.images_dir = self.base_dir / "images"
        self.ground_truth_dir = self.base_dir / "ground_truth" 
        self.extracted_text_dir = self.base_dir / "extracted_text"
        self.descriptions_dir = self.base_dir / "descriptions"
        
        # Module paths
        self.generator_script = Path("01_graph_generator/hebrew_graph_generator.py")
        self.extractor_script = Path("02_text_extractor/extract_text.py")
        self.descriptor_script = Path("03_graph_descriptor/describe_graph.py")
        
        print(f"Hebrew Graph Processing Pipeline")
        print(f"Base directory: {self.base_dir}")
        print(f"Font size: {self.font_size}")
    
    def run_command(self, command, description):
        """Run a subprocess command with error handling"""
        
        print(f"\n🔧 {description}...")
        print(f"Command: {' '.join(command)}")
        
        start_time = time.time()
        
        try:
            result = subprocess.run(
                command, 
                capture_output=True, 
                text=True, 
                check=True,
                cwd=Path.cwd()
            )
            
            elapsed = time.time() - start_time
            print(f"✅ {description} completed in {elapsed:.1f}s")
            
            # Show last few lines of output
            if result.stdout:
                lines = result.stdout.strip().split('\n')
                for line in lines[-3:]:
                    if line.strip():
                        print(f"   {line}")
            
            return True
            
        except subprocess.CalledProcessError as e:
            elapsed = time.time() - start_time
            print(f"❌ {description} failed after {elapsed:.1f}s")
            print(f"Error: {e}")
            if e.stdout:
                print("STDOUT:", e.stdout[-500:])  # Last 500 chars
            if e.stderr:
                print("STDERR:", e.stderr[-500:])  # Last 500 chars
            return False
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"❌ {description} failed after {elapsed:.1f}s")
            print(f"Unexpected error: {e}")
            return False
    
    def check_module_exists(self, script_path):
        """Check if a module script exists"""
        if not script_path.exists():
            print(f"❌ Module not found: {script_path}")
            return False
        return True
    
    def generate_graphs(self, count):
        """Step 1: Generate Hebrew graphs with ground truth"""
        
        print(f"\n{'='*60}")
        print(f"STEP 1: Generating {count} Hebrew Graphs")
        print(f"{'='*60}")
        
        if not self.check_module_exists(self.generator_script):
            return False
        
        # Create output directory structure for generator
        generator_output = Path("01_graph_generator/generated_data")
        
        command = [
            sys.executable, 
            str(self.generator_script),
            "--count", str(count),
            "--font-size", str(self.font_size),
            "--output-dir", str(generator_output)
        ]
        
        success = self.run_command(command, f"Generating {count} Hebrew graphs")
        
        if success:
            # Copy/link generated data to pipeline structure
            self.setup_pipeline_directories(generator_output)
        
        return success
    
    def setup_pipeline_directories(self, generator_output):
        """Set up pipeline directory structure"""
        
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Create symlinks or copy data to pipeline directories
        try:
            # On Windows, copying might be more reliable than symlinks
            import shutil
            
            if (generator_output / "images").exists():
                if self.images_dir.exists():
                    shutil.rmtree(self.images_dir)
                shutil.copytree(generator_output / "images", self.images_dir)
                
            if (generator_output / "ground_truth").exists():
                if self.ground_truth_dir.exists():
                    shutil.rmtree(self.ground_truth_dir)  
                shutil.copytree(generator_output / "ground_truth", self.ground_truth_dir)
                
            print(f"   📁 Pipeline directories set up")
            
        except Exception as e:
            print(f"   ⚠️  Could not set up pipeline directories: {e}")
    
    def extract_text(self):
        """Step 2: Extract text from all generated images"""
        
        print(f"\n{'='*60}")
        print(f"STEP 2: Extracting Text from Images")
        print(f"{'='*60}")
        
        if not self.check_module_exists(self.extractor_script):
            return False
        
        # Use generator output directly
        images_source = Path("01_graph_generator/generated_data/images")
        if not images_source.exists():
            print(f"❌ Images directory not found: {images_source}")
            return False
        
        self.extracted_text_dir.mkdir(parents=True, exist_ok=True)
        
        command = [
            sys.executable,
            str(self.extractor_script), 
            "--batch", str(images_source),
            "--output-dir", str(self.extracted_text_dir)
        ]
        
        return self.run_command(command, "Extracting text from images")
    
    def describe_graphs(self, compare_ground_truth=True):
        """Step 3: Describe graphs from extracted text"""
        
        print(f"\n{'='*60}")
        print(f"STEP 3: Describing Graphs from Text")
        print(f"{'='*60}")
        
        if not self.check_module_exists(self.descriptor_script):
            return False
        
        if not self.extracted_text_dir.exists():
            print(f"❌ Extracted text directory not found: {self.extracted_text_dir}")
            return False
        
        self.descriptions_dir.mkdir(parents=True, exist_ok=True)
        
        command = [
            sys.executable,
            str(self.descriptor_script),
            "--batch", str(self.extracted_text_dir),
            "--output-dir", str(self.descriptions_dir)
        ]
        
        # Add ground truth comparison if requested
        if compare_ground_truth:
            ground_truth_source = Path("01_graph_generator/generated_data/ground_truth")
            if ground_truth_source.exists():
                command.extend(["--compare-ground-truth", str(ground_truth_source)])
            else:
                print("   ⚠️  Ground truth directory not found, skipping comparison")
        
        return self.run_command(command, "Describing graphs from extracted text")
    
    def generate_pipeline_report(self):
        """Generate a summary report of the pipeline results"""
        
        print(f"\n{'='*60}")
        print(f"PIPELINE SUMMARY REPORT")
        print(f"{'='*60}")
        
        report = {
            'pipeline_completed': time.strftime('%Y-%m-%d %H:%M:%S'),
            'base_directory': str(self.base_dir),
            'font_size': self.font_size
        }
        
        # Count files in each directory
        directories_to_check = [
            ("images", self.images_dir, "*.png"),
            ("extracted_text", self.extracted_text_dir, "*_extracted.txt"),
            ("descriptions", self.descriptions_dir, "*_description.csv"),
            ("ground_truth", self.ground_truth_dir, "*.csv")
        ]
        
        for name, directory, pattern in directories_to_check:
            if directory.exists():
                files = list(directory.glob(pattern))
                report[f'{name}_count'] = len(files)
                print(f"📁 {name.title()}: {len(files)} files")
            else:
                report[f'{name}_count'] = 0
                print(f"📁 {name.title()}: Directory not found")
        
        # Save report
        report_path = self.base_dir / "pipeline_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n📋 Pipeline report saved: {report_path}")
        
        # Success metrics
        images_count = report.get('images_count', 0)
        extracted_count = report.get('extracted_text_count', 0)
        described_count = report.get('descriptions_count', 0)
        
        if images_count > 0:
            extraction_rate = extracted_count / images_count
            description_rate = described_count / max(extracted_count, 1)
            
            print(f"\n📊 Pipeline Success Rates:")
            print(f"   Text extraction: {extraction_rate:.1%} ({extracted_count}/{images_count})")
            print(f"   Graph description: {description_rate:.1%} ({described_count}/{extracted_count})")
            
            overall_success = (described_count / images_count) if images_count > 0 else 0
            print(f"   Overall pipeline: {overall_success:.1%}")
            
            if overall_success > 0.8:
                print(f"🎉 Excellent pipeline performance!")
            elif overall_success > 0.6:
                print(f"✅ Good pipeline performance!")
            else:
                print(f"⚠️  Pipeline performance needs improvement")
    
    def run_full_pipeline(self, count, extract=True, describe=True, compare=True):
        """Run the complete pipeline"""
        
        print(f"\n🚀 Starting Full Hebrew Graph Processing Pipeline")
        print(f"{'='*70}")
        print(f"Generating: {count} graphs")
        print(f"Font size: {self.font_size}")
        print(f"Output directory: {self.base_dir}")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        # Step 1: Generate graphs
        if not self.generate_graphs(count):
            print("❌ Pipeline failed at graph generation")
            return False
        
        # Step 2: Extract text (if requested)
        if extract:
            if not self.extract_text():
                print("❌ Pipeline failed at text extraction")
                return False
        
        # Step 3: Describe graphs (if requested) 
        if describe:
            if not self.describe_graphs(compare_ground_truth=compare):
                print("❌ Pipeline failed at graph description")
                return False
        
        # Generate summary report
        self.generate_pipeline_report()
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"⏱️  Total time: {total_time:.1f} seconds")
        print(f"📁 Results in: {self.base_dir}")
        print(f"{'='*70}")
        
        return True

def main():
    """Main function with argument parsing"""
    
    parser = argparse.ArgumentParser(
        description='Hebrew Graph Processing Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --generate 50                           # Generate 50 graphs only
  %(prog)s --generate 20 --extract                # Generate and extract text  
  %(prog)s --full-pipeline 100                    # Complete pipeline
  %(prog)s --full-pipeline 25 --font-size 16      # Custom font size
        """
    )
    
    # Main actions
    parser.add_argument('--generate', type=int, metavar='COUNT',
                       help='Generate COUNT Hebrew graphs with ground truth')
    parser.add_argument('--extract', action='store_true',
                       help='Extract text from generated images')
    parser.add_argument('--describe', action='store_true', 
                       help='Describe graphs from extracted text')
    parser.add_argument('--compare', action='store_true',
                       help='Compare results with ground truth')
    
    # Full pipeline shortcut
    parser.add_argument('--full-pipeline', type=int, metavar='COUNT',
                       help='Run complete pipeline with COUNT graphs')
    
    # Configuration
    parser.add_argument('--font-size', type=int, default=14,
                       help='Font size for generated graphs (default: 14)')
    parser.add_argument('--output-base', default='pipeline_data',
                       help='Base output directory (default: pipeline_data)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not any([args.generate, args.full_pipeline, args.extract, args.describe]):
        print("❌ No action specified. Use --generate, --full-pipeline, or other options.")
        parser.print_help()
        return 1
    
    try:
        # Create pipeline
        pipeline = HebrewGraphPipeline(
            base_dir=args.output_base,
            font_size=args.font_size
        )
        
        success = True
        
        # Full pipeline mode
        if args.full_pipeline:
            success = pipeline.run_full_pipeline(
                count=args.full_pipeline,
                extract=True,
                describe=True, 
                compare=True
            )
        
        # Individual steps mode
        else:
            if args.generate:
                success = pipeline.generate_graphs(args.generate)
                if not success:
                    return 1
            
            if args.extract and success:
                success = pipeline.extract_text()
                if not success:
                    return 1
            
            if args.describe and success:
                success = pipeline.describe_graphs(compare_ground_truth=args.compare)
                if not success:
                    return 1
        
        if success:
            print("\n🎉 All requested pipeline steps completed successfully!")
            
            # Show next steps
            if not args.extract and args.generate:
                print("💡 Next: python run_pipeline.py --extract --describe --compare")
            elif not args.describe and (args.extract or args.generate):
                print("💡 Next: python run_pipeline.py --describe --compare")
            
            return 0
        else:
            print("\n❌ Pipeline failed!")
            return 1
            
    except KeyboardInterrupt:
        print("\n⚠️  Pipeline interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
