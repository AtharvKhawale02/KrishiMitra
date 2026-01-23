#!/usr/bin/env python
"""
Organize PlantVillage Dataset for Training
This script organizes the PlantVillage dataset into proper train/validation splits.
"""

import os
import shutil
import random
from pathlib import Path

def organize_plantvillage_dataset():
    """Organize PlantVillage dataset into train/validation splits."""
    
    # Source and destination paths
    source_dir = Path("PlantVillage")
    dest_dir = Path("datasets/plantvillage_organized")
    
    # Create destination structure
    train_dir = dest_dir / "train"
    val_dir = dest_dir / "validation"
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Class mapping for our model
    class_mapping = {
        'Pepper__bell___healthy': 'Healthy',
        'Potato___healthy': 'Healthy', 
        'Tomato_healthy': 'Healthy',
        'Pepper__bell___Bacterial_spot': 'Bacterial_spot',
        'Tomato_Bacterial_spot': 'Bacterial_spot',
        'Potato___Early_blight': 'Early_blight',
        'Tomato_Early_blight': 'Early_blight',
        'Potato___Late_blight': 'Late_blight',
        'Tomato_Late_blight': 'Late_blight',
        'Tomato_Leaf_Mold': 'Leaf_Mold',
        'Tomato_Septoria_leaf_spot': 'Septoria_leaf_spot',
        'Tomato_Spider_mites_Two_spotted_spider_mite': 'Spider_mites',
        'Tomato__Target_Spot': 'Target_Spot',
        'Tomato__Tomato_mosaic_virus': 'Mosaic_virus',
        'Tomato__Tomato_YellowLeaf__Curl_Virus': 'Yellow_Curl_Virus'
    }
    
    total_images = 0
    
    print(f"🌱 Organizing PlantVillage dataset...")
    print(f"📂 Source: {source_dir}")
    print(f"📁 Destination: {dest_dir}")
    
    # Process each disease category
    for source_class, target_class in class_mapping.items():
        source_path = source_dir / source_class
        
        if not source_path.exists():
            print(f"⚠️ Warning: {source_class} not found, skipping...")
            continue
            
        # Create target directories
        train_class_dir = train_dir / target_class
        val_class_dir = val_dir / target_class
        train_class_dir.mkdir(exist_ok=True)
        val_class_dir.mkdir(exist_ok=True)
        
        # Get all images in this category
        image_files = list(source_path.glob("*.JPG")) + list(source_path.glob("*.jpg"))
        
        if not image_files:
            print(f"⚠️ No images found in {source_class}")
            continue
            
        # Shuffle and split (80% train, 20% validation)
        random.shuffle(image_files)
        split_point = int(len(image_files) * 0.8)
        
        train_files = image_files[:split_point]
        val_files = image_files[split_point:]
        
        # Copy files
        for i, img_file in enumerate(train_files):
            dest_file = train_class_dir / f"{target_class}_train_{i:04d}.jpg"
            shutil.copy2(img_file, dest_file)
            
        for i, img_file in enumerate(val_files):
            dest_file = val_class_dir / f"{target_class}_val_{i:04d}.jpg"
            shutil.copy2(img_file, dest_file)
            
        total_images += len(image_files)
        print(f"✅ {target_class}: {len(train_files)} train, {len(val_files)} validation")
    
    print(f"\n🎉 Dataset organization complete!")
    print(f"📊 Total images processed: {total_images}")
    print(f"📁 Organized data saved to: {dest_dir}")
    
    # Print summary
    print("\n📋 Dataset Summary:")
    for split in ['train', 'validation']:
        split_dir = dest_dir / split
        if split_dir.exists():
            for class_dir in split_dir.iterdir():
                if class_dir.is_dir():
                    count = len(list(class_dir.glob("*.jpg")))
                    print(f"  {split}/{class_dir.name}: {count} images")

if __name__ == "__main__":
    organize_plantvillage_dataset()
