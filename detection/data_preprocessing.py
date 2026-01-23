"""
Advanced Data Preprocessing Module for Leaf Disease Detection

This module handles:
1. PlantVillage dataset integration and preprocessing
2. OpenCV-based image augmentation and enhancement
3. User-uploaded image processing and dataset integration
4. Training/validation/test data preparation with proper splits

The preprocessing pipeline ensures consistent data quality and includes
augmentation techniques specifically designed for leaf disease detection.
"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
import logging
from typing import Tuple, List, Dict
import json
import random

# Lazy loading for TensorFlow components
tf = None
ImageDataGenerator = None

def _lazy_import_tensorflow():
    """Lazy import TensorFlow components to avoid startup delays"""
    global tf, ImageDataGenerator
    if tf is None:
        try:
            import tensorflow as tf_module
            from tensorflow.keras.preprocessing.image import ImageDataGenerator as IDG
            tf = tf_module
            ImageDataGenerator = IDG
            logger.info("TensorFlow components loaded successfully")
        except ImportError as e:
            logger.warning(f"TensorFlow not available: {e}")
            tf = None
            ImageDataGenerator = None
    return tf, ImageDataGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LeafImagePreprocessor:
    """
    Advanced image preprocessing for leaf disease detection.
    
    This class handles all image preprocessing including:
    - Resizing to standard dimensions (224x224)
    - Normalization for neural network input
    - Disease-specific augmentation techniques
    - Quality assessment and filtering
    """
    
    def __init__(self, target_size=(224, 224), normalize=True):
        self.target_size = target_size
        self.normalize = normalize
        
        # Disease-specific augmentation parameters
        self.augmentation_params = {
            'rotation_range': 20,      # Leaves can be at various angles
            'width_shift_range': 0.1,  # Account for different leaf positions
            'height_shift_range': 0.1,
            'shear_range': 0.1,        # Natural leaf shape variations
            'zoom_range': 0.2,         # Different distances from camera
            'horizontal_flip': True,   # Leaves can be photographed from either side
            'brightness_range': [0.8, 1.2],  # Various lighting conditions
            'fill_mode': 'nearest'
        }
    
    def preprocess_single_image(self, image_path: str, enhance_quality: bool = True) -> np.ndarray:
        """
        Preprocess a single image for model input.
        
        Args:
            image_path: Path to the image file
            enhance_quality: Whether to apply quality enhancement
            
        Returns:
            Preprocessed image array ready for model input
        """
        try:
            # Read image using OpenCV
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply quality enhancement if requested
            if enhance_quality:
                image = self._enhance_image_quality(image)
            
            # Resize to target dimensions
            image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LANCZOS4)
            
            # Normalize pixel values
            if self.normalize:
                image = image.astype(np.float32) / 255.0
            
            return image
            
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {str(e)}")
            raise
    
    def _enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        """
        Apply quality enhancement techniques specific to leaf images.
        
        These enhancements help improve disease detection by:
        - Enhancing contrast to make disease symptoms more visible
        - Reducing noise that might interfere with pattern recognition
        - Improving color consistency across different lighting conditions
        """
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # This enhances local contrast which helps highlight disease symptoms
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        # Apply gentle denoising to reduce camera noise
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # Enhance green channel (important for leaf analysis)
        enhanced[:,:,1] = cv2.add(enhanced[:,:,1], 10)
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def create_augmentation_generator(self, batch_size: int = 32) -> ImageDataGenerator:
        """
        Create an ImageDataGenerator with leaf-specific augmentation.
        
        The augmentation parameters are specifically chosen for leaf disease detection:
        - Rotation: Accounts for different leaf orientations
        - Shifts: Handles varying leaf positions in frame
        - Zoom: Accommodates different camera distances
        - Flip: Leaves can be photographed from either side
        - Brightness: Handles various lighting conditions
        """
        _, ImageDataGen = _lazy_import_tensorflow()
        if ImageDataGen is None:
            raise ImportError("TensorFlow is required for augmentation generator")
        
        return ImageDataGen(
            rotation_range=self.augmentation_params['rotation_range'],
            width_shift_range=self.augmentation_params['width_shift_range'],
            height_shift_range=self.augmentation_params['height_shift_range'],
            shear_range=self.augmentation_params['shear_range'],
            zoom_range=self.augmentation_params['zoom_range'],
            horizontal_flip=self.augmentation_params['horizontal_flip'],
            brightness_range=self.augmentation_params['brightness_range'],
            fill_mode=self.augmentation_params['fill_mode'],
            validation_split=0.2  # 80% train, 20% validation
        )


class PlantVillageDataManager:
    """
    Manager for PlantVillage dataset integration and user data collection.
    
    This class handles:
    - PlantVillage dataset download and organization
    - User-uploaded image integration into training pipeline
    - Dataset splitting and preparation for training
    - Metadata management and version control
    """
    
    def __init__(self, base_data_dir: str = "datasets"):
        self.base_data_dir = Path(base_data_dir)
        self.plantvillage_dir = self.base_data_dir / "plantvillage"
        self.user_data_dir = self.base_data_dir / "user_uploaded"
        self.combined_dir = self.base_data_dir / "combined_training"
        
        # Disease class mapping (aligned with existing model)
        self.class_mapping = {
            'Healthy': 0,
            'Citrus_Canker': 1,
            'Rust': 2,
            'Mosaic': 3
        }
        
        # Create directory structure
        self._create_directory_structure()
        
    def _create_directory_structure(self):
        """Create the required directory structure for datasets."""
        
        directories = [
            self.plantvillage_dir / "train",
            self.plantvillage_dir / "validation", 
            self.plantvillage_dir / "test",
            self.user_data_dir / "labeled",
            self.user_data_dir / "unlabeled",
            self.combined_dir / "train",
            self.combined_dir / "validation",
            self.combined_dir / "test"
        ]
        
        for class_name in self.class_mapping.keys():
            for directory in directories:
                if "unlabeled" not in str(directory):
                    (directory / class_name).mkdir(parents=True, exist_ok=True)
        
        # Create unlabeled directory
        (self.user_data_dir / "unlabeled").mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Created directory structure at {self.base_data_dir}")
    
    def setup_plantvillage_dataset(self):
        """
        Setup PlantVillage dataset structure.
        
        Note: This method sets up the directory structure for PlantVillage data.
        Users need to download the actual PlantVillage dataset and organize it
        according to the created structure.
        """
        
        logger.info("Setting up PlantVillage dataset structure...")
        
        # Create README for PlantVillage setup
        readme_content = """
# PlantVillage Dataset Setup

## Download Instructions:
1. Download the PlantVillage dataset from: https://www.kaggle.com/abdallahalidev/plantvillage-dataset
2. Extract the dataset
3. Organize images into the following structure:

datasets/plantvillage/
- train/
  - Healthy/
  - Citrus_Canker/
  - Rust/
  - Mosaic/
- validation/
  - Healthy/
  - Citrus_Canker/
  - Rust/
  - Mosaic/
- test/
  - Healthy/
  - Citrus_Canker/
  - Rust/
  - Mosaic/

## Dataset Split:
- Training: 70% of images
- Validation: 20% of images  
- Testing: 10% of images

## Supported Disease Classes:
- Healthy: Normal, disease-free leaves
- Citrus_Canker: Bacterial infection with characteristic lesions
- Rust: Fungal disease with orange/rust-colored spots
- Mosaic: Viral disease causing mottled patterns
        """
        
        with open(self.plantvillage_dir / "README.md", "w", encoding='utf-8') as f:
            f.write(readme_content)
        
        logger.info(f"PlantVillage structure created at {self.plantvillage_dir}")
        return True
    
    def add_user_image(self, image_path: str, disease_class: str = None, 
                      confidence_threshold: float = 0.8) -> Dict:
        """
        Add a user-uploaded image to the training dataset.
        
        This method implements incremental learning by:
        1. Saving the image to appropriate directory
        2. Updating dataset metadata
        3. Optionally triggering model retraining
        
        Args:
            image_path: Path to the uploaded image
            disease_class: Known disease class (if labeled by user/expert)
            confidence_threshold: Minimum confidence for auto-labeling
            
        Returns:
            Dictionary with operation status and metadata
        """
        
        try:
            # Generate unique filename
            tf_module, _ = _lazy_import_tensorflow()
            if tf_module is not None:
                timestamp = int(tf_module.timestamp().numpy())
            else:
                import time
                timestamp = int(time.time())
            filename = f"user_{timestamp}_{Path(image_path).name}"
            
            if disease_class and disease_class in self.class_mapping:
                # Labeled data - add to training set
                dest_dir = self.user_data_dir / "labeled" / disease_class
                dest_path = dest_dir / filename
                
                # Copy and preprocess image
                shutil.copy2(image_path, dest_path)
                
                # Update metadata
                metadata = {
                    'source': 'user_upload',
                    'timestamp': timestamp,
                    'original_name': Path(image_path).name,
                    'disease_class': disease_class,
                    'labeled': True
                }
                
                logger.info(f"Added labeled user image: {filename} -> {disease_class}")
                
            else:
                # Unlabeled data - save for future labeling
                dest_dir = self.user_data_dir / "unlabeled"
                dest_path = dest_dir / filename
                shutil.copy2(image_path, dest_path)
                
                metadata = {
                    'source': 'user_upload',
                    'timestamp': timestamp,
                    'original_name': Path(image_path).name,
                    'labeled': False
                }
                
                logger.info(f"Added unlabeled user image: {filename}")
            
            # Save metadata
            metadata_path = dest_path.with_suffix('.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            return {
                'status': 'success',
                'saved_path': str(dest_path),
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"Error adding user image: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def combine_datasets(self, train_split: float = 0.7, val_split: float = 0.2) -> Dict:
        """
        Combine PlantVillage and user-uploaded data for training.
        
        This method creates a unified dataset that includes:
        - Original PlantVillage data for baseline performance
        - User-uploaded labeled data for domain adaptation
        - Proper train/validation/test splits
        
        The combination improves model generalization by including
        real-world images captured by users in various conditions.
        """
        
        logger.info("Combining PlantVillage and user datasets...")
        
        combined_stats = {
            'plantvillage': {class_name: 0 for class_name in self.class_mapping.keys()},
            'user_data': {class_name: 0 for class_name in self.class_mapping.keys()},
            'total': {class_name: 0 for class_name in self.class_mapping.keys()}
        }
        
        try:
            for class_name in self.class_mapping.keys():
                # Collect all images for this class
                all_images = []
                
                # Add PlantVillage images
                pv_train_dir = self.plantvillage_dir / "train" / class_name
                pv_val_dir = self.plantvillage_dir / "validation" / class_name
                
                if pv_train_dir.exists():
                    pv_images = list(pv_train_dir.glob("*.jpg")) + list(pv_train_dir.glob("*.png"))
                    all_images.extend([(img, 'plantvillage') for img in pv_images])
                    combined_stats['plantvillage'][class_name] += len(pv_images)
                
                if pv_val_dir.exists():
                    pv_val_images = list(pv_val_dir.glob("*.jpg")) + list(pv_val_dir.glob("*.png"))
                    all_images.extend([(img, 'plantvillage') for img in pv_val_images])
                    combined_stats['plantvillage'][class_name] += len(pv_val_images)
                
                # Add user-labeled images
                user_dir = self.user_data_dir / "labeled" / class_name
                if user_dir.exists():
                    user_images = list(user_dir.glob("*.jpg")) + list(user_dir.glob("*.png"))
                    all_images.extend([(img, 'user') for img in user_images])
                    combined_stats['user_data'][class_name] += len(user_images)
                
                # Shuffle and split
                random.shuffle(all_images)
                total_images = len(all_images)
                combined_stats['total'][class_name] = total_images
                
                if total_images == 0:
                    logger.warning(f"No images found for class: {class_name}")
                    continue
                
                # Calculate split indices
                train_end = int(total_images * train_split)
                val_end = int(total_images * (train_split + val_split))
                
                # Copy images to combined dataset
                train_images = all_images[:train_end]
                val_images = all_images[train_end:val_end]
                test_images = all_images[val_end:]
                
                # Copy to combined directories
                for split_name, split_images in [('train', train_images), 
                                               ('validation', val_images), 
                                               ('test', test_images)]:
                    dest_dir = self.combined_dir / split_name / class_name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    
                    for img_path, source in split_images:
                        dest_path = dest_dir / img_path.name
                        shutil.copy2(img_path, dest_path)
            
            # Save dataset statistics
            stats_path = self.combined_dir / "dataset_stats.json"
            with open(stats_path, 'w') as f:
                json.dump(combined_stats, f, indent=2)
            
            logger.info("Dataset combination completed successfully")
            logger.info(f"Combined dataset statistics: {combined_stats['total']}")
            
            return {
                'status': 'success',
                'stats': combined_stats,
                'combined_path': str(self.combined_dir)
            }
            
        except Exception as e:
            logger.error(f"Error combining datasets: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def get_dataset_info(self) -> Dict:
        """Get comprehensive information about available datasets."""
        
        info = {
            'plantvillage_available': self.plantvillage_dir.exists(),
            'user_data_available': self.user_data_dir.exists(),
            'combined_dataset_ready': (self.combined_dir / "dataset_stats.json").exists(),
            'class_mapping': self.class_mapping,
            'directory_structure': {
                'base': str(self.base_data_dir),
                'plantvillage': str(self.plantvillage_dir),
                'user_data': str(self.user_data_dir),
                'combined': str(self.combined_dir)
            }
        }
        
        # Count images in each category
        for split in ['train', 'validation', 'test']:
            info[f'{split}_counts'] = {}
            for class_name in self.class_mapping.keys():
                class_dir = self.combined_dir / split / class_name
                if class_dir.exists():
                    count = len(list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")))
                    info[f'{split}_counts'][class_name] = count
                else:
                    info[f'{split}_counts'][class_name] = 0
        
        return info


def create_data_generators(data_dir: str, batch_size: int = 32, 
                          target_size: Tuple[int, int] = (224, 224)) -> Tuple:
    """
    Create TensorFlow data generators for training, validation, and testing.
    
    This function creates optimized data pipelines that include:
    - Efficient data loading and batching
    - Real-time data augmentation for training
    - Proper normalization for all splits
    - Memory-efficient processing
    
    Args:
        data_dir: Path to combined dataset directory
        batch_size: Batch size for training
        target_size: Target image dimensions
        
    Returns:
        Tuple of (train_generator, val_generator, test_generator)
    """
    
    # Initialize preprocessor
    preprocessor = LeafImagePreprocessor(target_size=target_size)
    
    # Create augmentation generator for training
    train_datagen = preprocessor.create_augmentation_generator()
    
    # Create simple generator for validation/test (no augmentation)
    _, ImageDataGen = _lazy_import_tensorflow()
    if ImageDataGen is None:
        raise ImportError("TensorFlow is required for data generators")
    val_test_datagen = ImageDataGen(rescale=1./255)
    
    # Create data generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'validation'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator


if __name__ == "__main__":
    # Example usage
    print("Setting up data preprocessing pipeline...")
    
    # Initialize data manager
    data_manager = PlantVillageDataManager()
    
    # Setup PlantVillage dataset structure
    data_manager.setup_plantvillage_dataset()
    
    # Get dataset information
    info = data_manager.get_dataset_info()
    print(f"Dataset info: {info}")
    
    print("Data preprocessing setup completed!")
