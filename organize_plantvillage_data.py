"""
Script to organize PlantVillage dataset for hybrid model training.

This script maps the existing PlantVillage classes to our 4-class structure:
- Healthy: All healthy plant images
- Citrus_Canker: Bacterial spot diseases (similar bacterial infection)
- Rust: Early/Late blight diseases (similar fungal patterns)
- Mosaic: Mosaic virus diseases
"""

import os
import shutil
from pathlib import Path
import random
import json
from collections import defaultdict

def organize_plantvillage_dataset():
    """Organize PlantVillage data into our training structure."""
    
    # Source directory (existing PlantVillage data)
    source_dir = Path("PlantVillage")
    
    # Target directory structure
    target_base = Path("datasets/combined_training")
    
    # Create target directories
    for split in ['train', 'validation', 'test']:
        for class_name in ['Healthy', 'Citrus_Canker', 'Rust', 'Mosaic']:
            (target_base / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Define class mapping from PlantVillage to our classes
    class_mapping = {
        # Healthy plants
        'Pepper__bell___healthy/': 'Healthy',
        'Potato___healthy/': 'Healthy', 
        'Tomato_healthy/': 'Healthy',
        
        # Bacterial infections (similar to Citrus Canker)
        'Pepper__bell___Bacterial_spot/': 'Citrus_Canker',
        'Tomato_Bacterial_spot/': 'Citrus_Canker',
        
        # Fungal diseases (similar to Rust)
        'Potato___Early_blight/': 'Rust',
        'Potato___Late_blight/': 'Rust',
        'Tomato_Early_blight/': 'Rust',
        'Tomato_Late_blight/': 'Rust',
        'Tomato_Leaf_Mold/': 'Rust',
        'Tomato_Septoria_leaf_spot/': 'Rust',
        'Tomato_Spider_mites_Two_spotted_spider_mite/': 'Rust',
        'Tomato__Target_Spot/': 'Rust',
        
        # Viral diseases (Mosaic)
        'Tomato__Tomato_mosaic_virus/': 'Mosaic',
        'Tomato__Tomato_YellowLeaf__Curl_Virus/': 'Mosaic'
    }
    
    stats = defaultdict(int)
    all_images_by_class = defaultdict(list)
    
    print("Organizing PlantVillage dataset...")
    
    # Collect all images by class
    for plantvillage_class, target_class in class_mapping.items():
        source_class_dir = source_dir / plantvillage_class
        
        if not source_class_dir.exists():
            print(f"Warning: {source_class_dir} not found, skipping...")
            continue
        
        # Find all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']:
            image_files.extend(source_class_dir.glob(ext))
        
        print(f"Found {len(image_files)} images in {plantvillage_class} -> {target_class}")
        
        all_images_by_class[target_class].extend(image_files)
        stats[f"source_{plantvillage_class}"] = len(image_files)
    
    # Split and copy images for each target class
    for target_class, image_list in all_images_by_class.items():
        if not image_list:
            print(f"Warning: No images found for class {target_class}")
            continue
        
        # Shuffle images
        random.shuffle(image_list)
        total_images = len(image_list)
        
        # Calculate split indices (70% train, 20% val, 10% test)
        train_end = int(total_images * 0.7)
        val_end = int(total_images * 0.9)
        
        splits = {
            'train': image_list[:train_end],
            'validation': image_list[train_end:val_end], 
            'test': image_list[val_end:]
        }
        
        print(f"\n{target_class} split:")
        for split_name, split_images in splits.items():
            print(f"  {split_name}: {len(split_images)} images")
            
            # Copy images
            target_split_dir = target_base / split_name / target_class
            
            for i, image_path in enumerate(split_images):
                # Create unique filename to avoid conflicts
                new_name = f"{target_class}_{split_name}_{i:04d}_{image_path.name}"
                target_path = target_split_dir / new_name
                
                try:
                    shutil.copy2(image_path, target_path)
                except Exception as e:
                    print(f"Error copying {image_path}: {e}")
            
            stats[f"{target_class}_{split_name}"] = len(split_images)
        
        stats[f"total_{target_class}"] = total_images
    
    # Save updated statistics
    dataset_stats = {
        "plantvillage": {
            "Healthy": stats.get("total_Healthy", 0),
            "Citrus_Canker": stats.get("total_Citrus_Canker", 0),
            "Rust": stats.get("total_Rust", 0),
            "Mosaic": stats.get("total_Mosaic", 0)
        },
        "user_data": {
            "Healthy": 2,  # Keep existing user data count
            "Citrus_Canker": 0,
            "Rust": 0,
            "Mosaic": 0
        },
        "total": {
            "Healthy": stats.get("total_Healthy", 0) + 2,
            "Citrus_Canker": stats.get("total_Citrus_Canker", 0),
            "Rust": stats.get("total_Rust", 0),
            "Mosaic": stats.get("total_Mosaic", 0)
        },
        "splits": {
            "train": {class_name: stats.get(f"{class_name}_train", 0) for class_name in ["Healthy", "Citrus_Canker", "Rust", "Mosaic"]},
            "validation": {class_name: stats.get(f"{class_name}_validation", 0) for class_name in ["Healthy", "Citrus_Canker", "Rust", "Mosaic"]},
            "test": {class_name: stats.get(f"{class_name}_test", 0) for class_name in ["Healthy", "Citrus_Canker", "Rust", "Mosaic"]}
        }
    }
    
    # Save statistics
    stats_path = target_base / "dataset_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(dataset_stats, f, indent=2)
    
    print(f"\nDataset organization completed!")
    print(f"Statistics saved to: {stats_path}")
    print(f"\nFinal dataset summary:")
    for class_name, count in dataset_stats["total"].items():
        print(f"  {class_name}: {count} images")
    
    return dataset_stats

if __name__ == "__main__":
    organize_plantvillage_dataset()