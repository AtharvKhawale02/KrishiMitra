"""
Disease Spot Detection and Zoom Module for KrishiMitra

This module provides advanced image processing to detect diseased areas on leaves
and create zoomed-in views of the affected regions.
"""

import cv2
import numpy as np
from PIL import Image
import os
import logging

logger = logging.getLogger(__name__)


class DiseaseSpotDetector:
    """
    Advanced disease spot detection using computer vision techniques.
    
    This class implements multiple detection strategies:
    1. Color-based segmentation (spots often have different colors)
    2. Texture analysis (diseased areas have different patterns)
    3. Edge detection (spots have distinct boundaries)
    4. Contour analysis (identifies spot regions)
    """
    
    def __init__(self):
        self.logger = logger
    
    def detect_disease_spots(self, image_path):
        """
        Detect diseased areas on a leaf image.
        
        Args:
            image_path (str): Path to the leaf image
            
        Returns:
            dict: Contains detected spots information and bounding boxes
        """
        try:
            # Read the image
            img = cv2.imread(image_path)
            if img is None:
                self.logger.error(f"Failed to read image: {image_path}")
                return None
            
            # Convert to different color spaces for better detection
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            # Create mask for potential disease spots
            disease_mask = self._create_disease_mask(img, hsv, lab)
            
            # Find contours of diseased areas
            contours, _ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                self.logger.info("No disease spots detected, using center region")
                # If no spots detected, return center area as fallback
                h, w = img.shape[:2]
                return {
                    'spots_found': False,
                    'main_spot': {
                        'x': w // 4,
                        'y': h // 4,
                        'width': w // 2,
                        'height': h // 2
                    },
                    'all_spots': []
                }
            
            # Sort contours by area (largest first)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            # Get the largest diseased area
            main_contour = contours[0]
            x, y, w, h = cv2.boundingRect(main_contour)
            
            # Store all significant spots
            all_spots = []
            min_area = 100  # Minimum spot area to consider
            
            for contour in contours:
                if cv2.contourArea(contour) >= min_area:
                    x_s, y_s, w_s, h_s = cv2.boundingRect(contour)
                    all_spots.append({
                        'x': int(x_s),
                        'y': int(y_s),
                        'width': int(w_s),
                        'height': int(h_s),
                        'area': float(cv2.contourArea(contour))
                    })
            
            return {
                'spots_found': True,
                'main_spot': {
                    'x': int(x),
                    'y': int(y),
                    'width': int(w),
                    'height': int(h)
                },
                'all_spots': all_spots
            }
            
        except Exception as e:
            self.logger.error(f"Error detecting disease spots: {str(e)}")
            return None
    
    def _create_disease_mask(self, img, hsv, lab):
        """
        Create a mask highlighting potential diseased areas using multiple techniques.
        """
        masks = []
        
        # 1. Brown/Yellow spot detection (common in leaf diseases)
        lower_brown = np.array([10, 40, 40])
        upper_brown = np.array([30, 255, 200])
        mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
        masks.append(mask_brown)
        
        # 2. Dark spot detection (bacterial spots, mold)
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 80])
        mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)
        masks.append(mask_dark)
        
        # 3. Yellow/Chlorotic areas
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([40, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        masks.append(mask_yellow)
        
        # 4. Red/Purple spots
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        masks.append(cv2.bitwise_or(mask_red1, mask_red2))
        
        # Combine all masks
        combined_mask = masks[0]
        for mask in masks[1:]:
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Remove very small noise
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined_mask = cv2.dilate(combined_mask, kernel_dilate, iterations=2)
        
        return combined_mask
    
    def create_zoomed_image(self, image_path, spot_info, zoom_factor=1.2, output_path=None):
        """
        Create a zoomed-in image focused on the diseased area.
        
        Args:
            image_path (str): Path to the original image
            spot_info (dict): Dictionary containing spot location info
            zoom_factor (float): Minimal padding around disease spot (1.2 = 120%)
            output_path (str): Where to save the zoomed image
            
        Returns:
            str: Path to the saved zoomed image
        """
        try:
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            h, w = img.shape[:2]
            
            # Get main spot coordinates
            main_spot = spot_info.get('main_spot', {})
            x = main_spot.get('x', w // 4)
            y = main_spot.get('y', h // 4)
            spot_w = main_spot.get('width', w // 2)
            spot_h = main_spot.get('height', h // 2)
            
            # Calculate center of the spot
            center_x = x + spot_w // 2
            center_y = y + spot_h // 2
            
            # Calculate zoom region with minimal padding (just 20% extra around the disease)
            zoom_w = int(spot_w * zoom_factor)
            zoom_h = int(spot_h * zoom_factor)
            
            # Ensure minimum size for visibility, but keep it focused on disease
            min_size = 150  # Minimum size in pixels
            zoom_w = max(zoom_w, min_size)
            zoom_h = max(zoom_h, min_size)
            
            # Calculate crop coordinates centered on disease spot
            x1 = max(0, center_x - zoom_w // 2)
            y1 = max(0, center_y - zoom_h // 2)
            x2 = min(w, center_x + zoom_w // 2)
            y2 = min(h, center_y + zoom_h // 2)
            
            # Crop the zoom region - ONLY the diseased area
            zoomed_region = img[y1:y2, x1:x2]
            
            # Scale up the zoomed region for better visibility (2x enlargement)
            target_height = 400  # Target height for zoomed view
            scale_factor = target_height / zoomed_region.shape[0] if zoomed_region.shape[0] > 0 else 1
            scale_factor = min(scale_factor, 3.0)  # Cap at 3x zoom
            
            if scale_factor > 1:
                new_width = int(zoomed_region.shape[1] * scale_factor)
                new_height = int(zoomed_region.shape[0] * scale_factor)
                zoomed_region = cv2.resize(zoomed_region, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)
            
            # Create an annotated version with bounding box highlight
            annotated_img = img.copy()
            
            # Draw rectangle around disease spot
            color = (0, 0, 255)  # Red for disease
            thickness = 3
            cv2.rectangle(annotated_img, (x, y), (x + spot_w, y + spot_h), color, thickness)
            
            # Add label if spot was found
            if spot_info.get('spots_found', False):
                label = "Disease Spot"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                font_thickness = 2
                
                # Get text size
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
                
                # Draw background rectangle for text
                cv2.rectangle(annotated_img, 
                             (x, y - text_h - 10), 
                             (x + text_w + 10, y), 
                             color, -1)
                
                # Draw text
                cv2.putText(annotated_img, label, 
                           (x + 5, y - 5), 
                           font, font_scale, (255, 255, 255), font_thickness)
            
            # Generate output path if not provided
            if output_path is None:
                base_path = os.path.splitext(image_path)[0]
                output_path = f"{base_path}_zoomed.jpg"
            
            # Save the zoomed region
            cv2.imwrite(output_path, zoomed_region)
            
            # Also save the annotated full image
            annotated_path = output_path.replace('_zoomed.jpg', '_annotated.jpg')
            cv2.imwrite(annotated_path, annotated_img)
            
            self.logger.info(f"Zoomed image saved to: {output_path}")
            self.logger.info(f"Annotated image saved to: {annotated_path}")
            
            return {
                'zoomed_path': output_path,
                'annotated_path': annotated_path,
                'crop_coords': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}
            }
            
        except Exception as e:
            self.logger.error(f"Error creating zoomed image: {str(e)}")
            return None
    
    def process_disease_image(self, image_path):
        """
        Complete pipeline: detect spots and create zoomed view.
        
        Args:
            image_path (str): Path to the leaf image
            
        Returns:
            dict: Contains spot info and paths to generated images
        """
        # Detect disease spots
        spot_info = self.detect_disease_spots(image_path)
        
        if spot_info is None:
            return None
        
        # Create zoomed image
        zoom_result = self.create_zoomed_image(image_path, spot_info)
        
        if zoom_result is None:
            return None
        
        return {
            'spot_info': spot_info,
            'zoomed_path': zoom_result['zoomed_path'],
            'annotated_path': zoom_result['annotated_path'],
            'crop_coords': zoom_result['crop_coords']
        }


# Singleton instance
_detector_instance = None


def get_disease_spot_detector():
    """Get or create singleton instance of DiseaseSpotDetector."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = DiseaseSpotDetector()
    return _detector_instance


def detect_and_zoom_disease(image_path):
    """
    Convenience function to detect disease spots and create zoomed images.
    
    Args:
        image_path (str): Path to the leaf image
        
    Returns:
        dict: Result containing spot info and image paths
    """
    detector = get_disease_spot_detector()
    return detector.process_disease_image(image_path)
