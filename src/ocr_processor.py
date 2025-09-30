"""
OCR Processing Module for Hebrew and Numeric Text Recognition
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import easyocr
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HebrewOCRProcessor:
    """
    OCR processor specialized for Hebrew and numeric text recognition
    """
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize the OCR processor
        
        Args:
            use_gpu: Whether to use GPU acceleration if available
        """
        self.use_gpu = use_gpu
        # Initialize EasyOCR with Hebrew and English support
        self.reader = easyocr.Reader(['he', 'en'], gpu=use_gpu)
        logger.info("HebrewOCR processor initialized")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR accuracy
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Denoise
        denoised = cv2.medianBlur(enhanced, 3)
        
        # Adaptive thresholding for better text clarity
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        return binary
    
    def extract_text_regions(self, image: np.ndarray, confidence_threshold: float = 0.5) -> List[Dict]:
        """
        Extract text regions from image using OCR
        
        Args:
            image: Input image
            confidence_threshold: Minimum confidence for text detection
            
        Returns:
            List of text regions with bounding boxes, text, and confidence
        """
        # Preprocess image
        processed_image = self.preprocess_image(image)
        
        # Run OCR
        results = self.reader.readtext(processed_image)
        
        text_regions = []
        for (bbox, text, confidence) in results:
            if confidence >= confidence_threshold:
                # Convert bbox to more convenient format
                x1, y1 = bbox[0]
                x2, y2 = bbox[2]
                
                text_region = {
                    'bbox': {
                        'x1': int(x1), 'y1': int(y1),
                        'x2': int(x2), 'y2': int(y2)
                    },
                    'text': text.strip(),
                    'confidence': confidence,
                    'is_hebrew': self._contains_hebrew(text),
                    'is_numeric': self._is_numeric(text)
                }
                text_regions.append(text_region)
        
        logger.info(f"Extracted {len(text_regions)} text regions")
        return text_regions
    
    def _contains_hebrew(self, text: str) -> bool:
        """
        Check if text contains Hebrew characters
        
        Args:
            text: Input text string
            
        Returns:
            True if text contains Hebrew characters
        """
        hebrew_range = range(0x0590, 0x05FF)  # Hebrew Unicode block
        return any(ord(char) in hebrew_range for char in text)
    
    def _is_numeric(self, text: str) -> bool:
        """
        Check if text is numeric (including Hebrew numerals if needed)
        
        Args:
            text: Input text string
            
        Returns:
            True if text represents a number
        """
        # Clean text for numeric check
        cleaned_text = text.replace(',', '').replace(' ', '')
        
        # Check for standard numerics
        try:
            float(cleaned_text)
            return True
        except ValueError:
            pass
        
        # Check for percentage
        if cleaned_text.endswith('%'):
            try:
                float(cleaned_text[:-1])
                return True
            except ValueError:
                pass
        
        return False
    
    def classify_text_regions(self, text_regions: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Classify text regions into categories (labels, values, titles, etc.)
        
        Args:
            text_regions: List of text regions from extract_text_regions
            
        Returns:
            Dictionary with classified text regions
        """
        classified = {
            'axis_labels': [],
            'data_labels': [],
            'numeric_values': [],
            'titles': [],
            'other': []
        }
        
        for region in text_regions:
            text = region['text']
            bbox = region['bbox']
            
            # Simple heuristics for classification
            if region['is_numeric']:
                classified['numeric_values'].append(region)
            elif len(text) > 20:  # Likely title or long description
                classified['titles'].append(region)
            elif region['is_hebrew'] or (len(text) <= 20 and not region['is_numeric']):
                # Determine if it's axis label or data label based on position
                # This is a simplified heuristic - can be improved with more sophisticated logic
                width = bbox['x2'] - bbox['x1']
                height = bbox['y2'] - bbox['y1']
                
                if width > height * 2:  # Wide text, likely axis label
                    classified['axis_labels'].append(region)
                else:
                    classified['data_labels'].append(region)
            else:
                classified['other'].append(region)
        
        return classified
