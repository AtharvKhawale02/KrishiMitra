"""
Quick script to organize a subset of PlantVillage data for training
"""

import os
import shutil
from pathlib import Path
import random
import json

def quick_organize():
    """Organize a subset of PlantVillage data quickly."""
    
    source_dir = Path("PlantVillage")
    target_base = Path("datasets/combined_training")
    
    # Create directories
    for split in ['train', 'validation', 'test']:
        for class_name in ['Healthy', 'Citrus_Canker', 'Rust', 'Mosaic']:
            (target_base / split / class_name).mkdir(parents=True, exist_ok=True)
    
    # Class mapping - taking smaller subset for quick training
    mappings = [
        ('Tomato_healthy/', 'Healthy', 500),
        ('Tomato_Bacterial_spot/', 'Citrus_Canker', 500),
        ('Tomato_Early_blight/', 'Rust', 500),
        ('Tomato__Tomato_mosaic_virus/', 'Mosaic', 500)
    ]
    
    stats = {"train": {}, "validation": {}, "test": {}, "total": {}}
    
    for source_folder, target_class, max_images in mappings:
        source_path = source_dir / source_folder
        
        if not source_path.exists():
            print(f"Warning: {source_path} not found")
            continue
            
        # Get image files
        images = list(source_path.glob("*.jpg"))[:max_images]
        print(f"Found {len(images)} images in {source_folder}")
        
        if len(images) == 0:
            continue
            
        # Shuffle and split
        random.shuffle(images)
        train_end = int(len(images) * 0.7)
        val_end = int(len(images) * 0.9)
        
        splits = {
            'train': images[:train_end],
            'validation': images[train_end:val_end],
            'test': images[val_end:]
        }
        
        for split_name, split_images in splits.items():
            target_dir = target_base / split_name / target_class
            stats[split_name][target_class] = len(split_images)
            
            for i, img_path in enumerate(split_images):
                new_name = f"{target_class}_{i:04d}.jpg"
                target_path = target_dir / new_name
                shutil.copy2(img_path, target_path)
        
        stats["total"][target_class] = len(images)
        print(f"Organized {len(images)} images for {target_class}")
    
    # Update stats file
    with open(target_base / "dataset_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("Quick organization completed!")
    return stats

if __name__ == "__main__":
    quick_organize()