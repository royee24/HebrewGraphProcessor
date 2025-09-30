"""
Main Processing Pipeline for Hebrew Graph Data Extraction
"""

import cv2
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
import os

from .ocr_processor import HebrewOCRProcessor
from .graph_processor import GraphStructureAnalyzer

logger = logging.getLogger(__name__)


class HebrewGraphProcessor:
    """
    Main pipeline for processing Hebrew graph images and extracting data
    """
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize the graph processor pipeline
        
        Args:
            use_gpu: Whether to use GPU acceleration for OCR
        """
        self.ocr_processor = HebrewOCRProcessor(use_gpu=use_gpu)
        self.graph_analyzer = GraphStructureAnalyzer()
        logger.info("Hebrew Graph Processor pipeline initialized")
    
    def process_graph_image(self, image_path: str, output_csv_path: Optional[str] = None,
                          graph_type: str = 'auto', confidence_threshold: float = 0.5) -> pd.DataFrame:
        """
        Process a single graph image and extract data
        
        Args:
            image_path: Path to the input graph image
            output_csv_path: Path for output CSV file (optional)
            graph_type: Type of graph ('line', 'bar', 'scatter', 'auto')
            confidence_threshold: Minimum confidence for OCR text detection
            
        Returns:
            DataFrame containing extracted graph data
        """
        logger.info(f"Processing graph image: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Step 1: Extract text regions using OCR
        logger.info("Extracting text regions...")
        text_regions = self.ocr_processor.extract_text_regions(image, confidence_threshold)
        classified_text = self.ocr_processor.classify_text_regions(text_regions)
        
        # Step 2: Analyze graph structure
        logger.info("Analyzing graph structure...")
        axes = self.graph_analyzer.detect_axes(image)
        data_points = self.graph_analyzer.detect_data_points(image, graph_type)
        
        # Step 3: Estimate axis ranges from OCR text
        axis_ranges = self.graph_analyzer.estimate_axis_ranges(image, axes, text_regions)
        
        # Step 4: Convert pixel coordinates to data coordinates
        logger.info("Converting coordinates to data values...")
        data_coordinates = self.graph_analyzer.map_pixel_to_data_coordinates(
            data_points, axes, axis_ranges, image.shape
        )
        
        # Step 5: Associate labels with data points
        logger.info("Associating labels with data points...")
        labeled_data = self._associate_labels_with_data(
            data_coordinates, classified_text, image.shape
        )
        
        # Step 6: Create DataFrame
        df = self._create_dataframe(labeled_data, classified_text)
        
        # Step 7: Save to CSV if path provided
        if output_csv_path:
            self._save_to_csv(df, output_csv_path)
            logger.info(f"Data saved to: {output_csv_path}")
        
        return df
    
    def process_batch(self, input_directory: str, output_directory: str, 
                     file_pattern: str = "*.{jpg,jpeg,png,bmp}") -> Dict[str, pd.DataFrame]:
        """
        Process a batch of graph images
        
        Args:
            input_directory: Directory containing graph images
            output_directory: Directory for output CSV files
            file_pattern: Pattern for matching image files
            
        Returns:
            Dictionary mapping image filenames to extracted DataFrames
        """
        input_path = Path(input_directory)
        output_path = Path(output_directory)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all image files
        image_files = []
        for ext in ['jpg', 'jpeg', 'png', 'bmp']:
            image_files.extend(input_path.glob(f"*.{ext}"))
        
        results = {}
        
        for image_file in image_files:
            try:
                # Generate output CSV path
                csv_filename = image_file.stem + '.csv'
                csv_path = output_path / csv_filename
                
                # Process the image
                logger.info(f"Processing: {image_file.name}")
                df = self.process_graph_image(str(image_file), str(csv_path))
                results[image_file.name] = df
                
            except Exception as e:
                logger.error(f"Error processing {image_file.name}: {str(e)}")
                continue
        
        logger.info(f"Batch processing completed. Processed {len(results)} images.")
        return results
    
    def _associate_labels_with_data(self, data_coordinates: List[Tuple[float, float]], 
                                  classified_text: Dict[str, List[Dict]], 
                                  image_shape: Tuple[int, int]) -> List[Dict]:
        """
        Associate text labels with data points based on proximity
        
        Args:
            data_coordinates: List of (x, y) data coordinates
            classified_text: Classified text regions from OCR
            image_shape: Shape of the image
            
        Returns:
            List of dictionaries containing data points with associated labels
        """
        labeled_data = []
        
        # Get relevant text labels (data labels and possibly axis labels)
        data_labels = classified_text.get('data_labels', [])
        
        for i, (data_x, data_y) in enumerate(data_coordinates):
            # Find the closest label to this data point
            closest_label = None
            min_distance = float('inf')
            
            # Convert data coordinates back to approximate pixel coordinates for distance calculation
            height, width = image_shape[:2]
            pixel_x = data_x * width / 100  # Rough approximation
            pixel_y = (1 - data_y / 100) * height  # Rough approximation
            
            for label_region in data_labels:
                label_bbox = label_region['bbox']
                label_center_x = (label_bbox['x1'] + label_bbox['x2']) / 2
                label_center_y = (label_bbox['y1'] + label_bbox['y2']) / 2
                
                # Calculate distance
                distance = np.sqrt((pixel_x - label_center_x)**2 + (pixel_y - label_center_y)**2)
                
                if distance < min_distance:
                    min_distance = distance
                    closest_label = label_region
            
            # Create labeled data point
            data_point = {
                'index': i,
                'x_value': data_x,
                'y_value': data_y,
                'label': closest_label['text'] if closest_label else f"Point_{i+1}",
                'label_confidence': closest_label['confidence'] if closest_label else 0.0
            }
            
            labeled_data.append(data_point)
        
        return labeled_data
    
    def _create_dataframe(self, labeled_data: List[Dict], classified_text: Dict[str, List[Dict]]) -> pd.DataFrame:
        """
        Create a pandas DataFrame from the labeled data
        
        Args:
            labeled_data: List of labeled data points
            classified_text: Classified text regions
            
        Returns:
            DataFrame with the extracted data
        """
        # Create basic DataFrame
        df = pd.DataFrame(labeled_data)
        
        # Try to identify axis labels for column names
        axis_labels = classified_text.get('axis_labels', [])
        titles = classified_text.get('titles', [])
        
        # Rename columns based on detected labels
        if axis_labels:
            # Simple heuristic: first axis label is x, second is y
            if len(axis_labels) >= 2:
                x_label = axis_labels[0]['text']
                y_label = axis_labels[1]['text']
                df = df.rename(columns={'x_value': x_label, 'y_value': y_label})
        
        # Add metadata columns
        df['graph_title'] = titles[0]['text'] if titles else "Extracted Graph Data"
        
        return df
    
    def _save_to_csv(self, df: pd.DataFrame, output_path: str):
        """
        Save DataFrame to CSV with proper Hebrew encoding
        
        Args:
            df: DataFrame to save
            output_path: Path for the output CSV file
        """
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save with UTF-8 encoding to properly handle Hebrew text
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    def get_processing_summary(self, df: pd.DataFrame, classified_text: Dict[str, List[Dict]]) -> Dict:
        """
        Generate a summary of the processing results
        
        Args:
            df: Processed DataFrame
            classified_text: Classified text regions
            
        Returns:
            Dictionary containing processing summary
        """
        summary = {
            'total_data_points': len(df),
            'hebrew_labels_detected': sum(1 for region in classified_text.get('data_labels', []) if region['is_hebrew']),
            'numeric_values_detected': len(classified_text.get('numeric_values', [])),
            'axis_labels_detected': len(classified_text.get('axis_labels', [])),
            'titles_detected': len(classified_text.get('titles', [])),
            'columns': list(df.columns),
            'data_preview': df.head().to_dict() if not df.empty else {}
        }
        
        return summary
