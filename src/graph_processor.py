"""
Graph Processing Module for Visual Structure Analysis and Data Extraction
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from scipy import ndimage
from skimage import feature, measure

logger = logging.getLogger(__name__)


class GraphStructureAnalyzer:
    """
    Analyzes graph structure to identify axes, data points, and visual elements
    """
    
    def __init__(self):
        """Initialize the graph structure analyzer"""
        logger.info("Graph structure analyzer initialized")
    
    def detect_axes(self, image: np.ndarray) -> Dict[str, List[Tuple[int, int, int, int]]]:
        """
        Detect main axes lines in the graph
        
        Args:
            image: Input graph image
            
        Returns:
            Dictionary containing detected horizontal and vertical lines
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines using Hough transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                               minLineLength=50, maxLineGap=10)
        
        horizontal_lines = []
        vertical_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate line angle
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                
                # Classify lines as horizontal or vertical
                if abs(angle) < 15 or abs(angle) > 165:  # Horizontal lines
                    horizontal_lines.append((x1, y1, x2, y2))
                elif 75 < abs(angle) < 105:  # Vertical lines
                    vertical_lines.append((x1, y1, x2, y2))
        
        return {
            'horizontal': horizontal_lines,
            'vertical': vertical_lines
        }
    
    def detect_data_points(self, image: np.ndarray, graph_type: str = 'auto') -> List[Tuple[int, int]]:
        """
        Detect data points in the graph
        
        Args:
            image: Input graph image
            graph_type: Type of graph ('line', 'bar', 'scatter', 'auto')
            
        Returns:
            List of (x, y) coordinates of data points
        """
        if graph_type == 'auto':
            graph_type = self._detect_graph_type(image)
        
        if graph_type == 'line':
            return self._detect_line_points(image)
        elif graph_type == 'bar':
            return self._detect_bar_centers(image)
        elif graph_type == 'scatter':
            return self._detect_scatter_points(image)
        else:
            # Default to line detection
            return self._detect_line_points(image)
    
    def _detect_graph_type(self, image: np.ndarray) -> str:
        """
        Automatically detect the type of graph
        
        Args:
            image: Input graph image
            
        Returns:
            Detected graph type
        """
        # Simple heuristic based on image analysis
        # This can be improved with more sophisticated ML approaches
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        edges = cv2.Canny(gray, 50, 150)
        
        # Count horizontal and vertical edges
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        
        horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
        
        h_count = np.sum(horizontal_lines > 0)
        v_count = np.sum(vertical_lines > 0)
        
        # Simple classification logic
        if v_count > h_count * 1.5:
            return 'bar'
        else:
            return 'line'  # Default to line graph
    
    def _detect_line_points(self, image: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detect points on line graphs
        
        Args:
            image: Input graph image
            
        Returns:
            List of line points
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Use edge detection to find the line
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        points = []
        for contour in contours:
            # Approximate the contour
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Extract points from the approximated contour
            for point in approx:
                x, y = point[0]
                points.append((int(x), int(y)))
        
        # Sort points by x-coordinate for line graphs
        points.sort(key=lambda p: p[0])
        
        return points
    
    def _detect_bar_centers(self, image: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detect centers of bars in bar charts
        
        Args:
            image: Input graph image
            
        Returns:
            List of bar center points
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Threshold to find bars
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bar_centers = []
        for contour in contours:
            # Calculate area to filter out small noise
            area = cv2.contourArea(contour)
            if area > 100:  # Minimum area threshold
                # Calculate centroid
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    bar_centers.append((cx, cy))
        
        return bar_centers
    
    def _detect_scatter_points(self, image: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detect scatter plot points
        
        Args:
            image: Input graph image
            
        Returns:
            List of scatter points
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Use HoughCircles to detect circular markers
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20,
                                  param1=50, param2=30, minRadius=1, maxRadius=10)
        
        points = []
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :]:
                points.append((int(circle[0]), int(circle[1])))
        
        return points
    
    def estimate_axis_ranges(self, image: np.ndarray, axes: Dict, 
                           text_regions: List[Dict]) -> Dict[str, Tuple[float, float]]:
        """
        Estimate the value ranges of x and y axes
        
        Args:
            image: Input graph image
            axes: Detected axes from detect_axes
            text_regions: Text regions from OCR
            
        Returns:
            Dictionary with x and y axis ranges
        """
        # Find numeric values that are likely axis labels
        numeric_regions = [r for r in text_regions if r['is_numeric']]
        
        # Separate x and y axis values based on position
        x_values = []
        y_values = []
        
        image_height, image_width = image.shape[:2]
        
        for region in numeric_regions:
            bbox = region['bbox']
            center_x = (bbox['x1'] + bbox['x2']) / 2
            center_y = (bbox['y1'] + bbox['y2']) / 2
            
            try:
                value = float(region['text'].replace(',', '').replace('%', ''))
                
                # Heuristic: values near bottom are likely x-axis labels
                if center_y > image_height * 0.8:
                    x_values.append(value)
                # Values near left edge are likely y-axis labels
                elif center_x < image_width * 0.2:
                    y_values.append(value)
            except ValueError:
                continue
        
        # Estimate ranges
        x_range = (min(x_values), max(x_values)) if x_values else (0, 100)
        y_range = (min(y_values), max(y_values)) if y_values else (0, 100)
        
        return {'x_range': x_range, 'y_range': y_range}
    
    def map_pixel_to_data_coordinates(self, pixel_points: List[Tuple[int, int]], 
                                    axes: Dict, axis_ranges: Dict, 
                                    image_shape: Tuple[int, int]) -> List[Tuple[float, float]]:
        """
        Convert pixel coordinates to data coordinates
        
        Args:
            pixel_points: List of (x, y) pixel coordinates
            axes: Detected axes information
            axis_ranges: Axis value ranges
            image_shape: Shape of the image (height, width)
            
        Returns:
            List of (x, y) data coordinates
        """
        height, width = image_shape[:2]
        x_range = axis_ranges['x_range']
        y_range = axis_ranges['y_range']
        
        data_points = []
        
        for px, py in pixel_points:
            # Convert pixel to normalized coordinates (0-1)
            norm_x = px / width
            norm_y = 1 - (py / height)  # Flip y-axis (image origin is top-left)
            
            # Map to data coordinate ranges
            data_x = x_range[0] + norm_x * (x_range[1] - x_range[0])
            data_y = y_range[0] + norm_y * (y_range[1] - y_range[0])
            
            data_points.append((data_x, data_y))
        
        return data_points
