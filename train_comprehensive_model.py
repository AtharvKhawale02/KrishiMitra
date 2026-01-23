#!/usr/bin/env python
"""
Train Comprehensive Hybrid Model on PlantVillage Dataset

This script trains a hybrid CNN+Transformer model on the full PlantVillage dataset
with 11 classes (10 diseases + healthy) for accurate disease detection.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os
import logging
from datetime import datetime
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_comprehensive_hybrid_model(input_shape=(224, 224, 3), num_classes=11):
    """
    Create a comprehensive hybrid CNN+Transformer model for plant disease detection.
    
    This model combines:
    1. CNN layers for local feature extraction (disease spots, lesions)
    2. Multi-head attention for global spatial relationships
    3. Dense layers for final classification
    
    The model is specifically designed for plant disease detection with:
    - Batch normalization for stable training
    - Dropout for regularization
    - Global average pooling to reduce overfitting
    """
    
    inputs = keras.Input(shape=input_shape)
    
    # CNN Feature Extraction Layers
    # First block - detect basic patterns
    x = keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.MaxPooling2D((2, 2))(x)
    x = keras.layers.Dropout(0.25)(x)
    
    # Second block - detect disease-specific patterns
    x = keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.MaxPooling2D((2, 2))(x)
    x = keras.layers.Dropout(0.25)(x)
    
    # Third block - extract complex disease features
    x = keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.MaxPooling2D((2, 2))(x)
    x = keras.layers.Dropout(0.25)(x)
    
    # Fourth block - high-level feature extraction
    x = keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = keras.layers.MaxPooling2D((2, 2))(x)
    x = keras.layers.Dropout(0.3)(x)
    
    # Reshape for attention mechanism
    shape = tf.shape(x)
    x = keras.layers.Reshape((shape[1] * shape[2], shape[3]))(x)
    
    # Multi-Head Attention Layer - focus on diseased regions  
    attention_output = keras.layers.MultiHeadAttention(
        num_heads=8,
        key_dim=256 // 8,
        dropout=0.1
    )(x, x)
    
    # Add & Norm
    x = keras.layers.Add()([x, attention_output])
    x = keras.layers.LayerNormalization()(x)
    
    # Global Average Pooling to create final feature vector
    x = keras.layers.GlobalAveragePooling1D()(x)
    
    # Dense layers for classification
    x = keras.layers.Dense(512, activation='relu')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(0.5)(x)
    
    x = keras.layers.Dense(256, activation='relu')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(0.3)(x)
    
    # Output layer with softmax for multi-class classification
    outputs = keras.layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = keras.Model(inputs, outputs, name='comprehensive_hybrid_model')
    
    return model

def create_data_generators(data_dir, batch_size=32, target_size=(224, 224)):
    """
    Create data generators with comprehensive augmentation for robust training.
    
    Augmentation includes:
    - Rotation: Simulate different leaf orientations
    - Width/Height shifts: Handle varied leaf positioning
    - Shear: Account for different leaf shapes
    - Zoom: Handle different distances/scales
    - Horizontal flip: Natural variation
    - Brightness: Different lighting conditions
    """
    
    # Training data generator with comprehensive augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=30,           # Rotate leaves up to 30 degrees
        width_shift_range=0.2,       # Shift horizontally
        height_shift_range=0.2,      # Shift vertically  
        shear_range=0.2,            # Shear transformation
        zoom_range=0.2,             # Zoom in/out
        horizontal_flip=True,        # Mirror flip
        brightness_range=[0.8, 1.2], # Brightness variation
        fill_mode='nearest'
    )
    
    # Validation data generator (only rescaling)
    val_datagen = ImageDataGenerator(rescale=1.0/255.0)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    
    validation_generator = val_datagen.flow_from_directory(
        os.path.join(data_dir, 'validation'),
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False,
        seed=42
    )
    
    return train_generator, validation_generator

def train_comprehensive_model():
    """
    Train the comprehensive hybrid model on the full PlantVillage dataset.
    """
    
    logger.info("🚀 Starting comprehensive hybrid model training...")
    
    # Paths
    data_dir = "datasets/plantvillage_organized"
    model_dir = Path("trained_models")
    model_dir.mkdir(exist_ok=True)
    
    # Create timestamp for this training run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Training configuration
    batch_size = 32
    epochs = 50
    learning_rate = 0.001
    
    # Create data generators
    logger.info("📊 Creating data generators...")
    train_gen, val_gen = create_data_generators(
        data_dir=data_dir,
        batch_size=batch_size,
        target_size=(224, 224)
    )
    
    # Get number of classes from generator
    num_classes = train_gen.num_classes
    class_names = list(train_gen.class_indices.keys())
    
    logger.info(f"📈 Dataset Info:")
    logger.info(f"   Classes: {num_classes}")
    logger.info(f"   Class names: {class_names}")
    logger.info(f"   Training samples: {train_gen.samples}")
    logger.info(f"   Validation samples: {val_gen.samples}")
    
    # Create model
    logger.info("🏗️ Creating comprehensive hybrid model...")
    model = create_comprehensive_hybrid_model(
        input_shape=(224, 224, 3),
        num_classes=num_classes
    )
    
    # Compile model with Adam optimizer
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_3_accuracy']
    )
    
    # Model summary
    logger.info(f"🔧 Model Parameters: {model.count_params():,}")
    logger.info(f"📋 Model Summary:")
    model.summary()
    
    # Create callbacks
    model_path = model_dir / f"comprehensive_hybrid_{timestamp}"
    model_path.mkdir(exist_ok=True)
    
    callbacks = [
        # Early stopping to prevent overfitting
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        
        # Save best model
        ModelCheckpoint(
            filepath=str(model_path / "best_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
            mode='max'
        ),
        
        # Reduce learning rate when validation accuracy plateaus
        ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
            mode='max'
        )
    ]
    
    # Calculate steps per epoch
    steps_per_epoch = train_gen.samples // batch_size
    validation_steps = val_gen.samples // batch_size
    
    logger.info(f"🎯 Training Configuration:")
    logger.info(f"   Batch size: {batch_size}")
    logger.info(f"   Epochs: {epochs}")
    logger.info(f"   Learning rate: {learning_rate}")
    logger.info(f"   Steps per epoch: {steps_per_epoch}")
    logger.info(f"   Validation steps: {validation_steps}")
    
    # Start training
    logger.info("🏃‍♂️ Starting training...")
    
    try:
        history = model.fit(
            train_gen,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_gen,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        # Training completed successfully
        final_val_accuracy = max(history.history['val_accuracy'])
        final_val_top3_accuracy = max(history.history['val_top_3_accuracy'])
        
        logger.info("🎉 Training completed successfully!")
        logger.info(f"📊 Results:")
        logger.info(f"   Best Validation Accuracy: {final_val_accuracy:.4f}")
        logger.info(f"   Best Top-3 Accuracy: {final_val_top3_accuracy:.4f}")
        logger.info(f"   Model saved to: {model_path}/best_model.h5")
        
        # Save class mapping
        class_mapping = {
            'class_indices': train_gen.class_indices,
            'index_to_class': {v: k for k, v in train_gen.class_indices.items()},
            'num_classes': num_classes,
            'training_timestamp': timestamp,
            'final_val_accuracy': float(final_val_accuracy),
            'final_val_top3_accuracy': float(final_val_top3_accuracy)
        }
        
        import json
        with open(model_path / "class_mapping.json", 'w') as f:
            json.dump(class_mapping, f, indent=2)
        
        logger.info(f"💾 Class mapping saved to: {model_path}/class_mapping.json")
        
        return {
            'status': 'success',
            'model_path': str(model_path / "best_model.h5"),
            'accuracy': final_val_accuracy,
            'top3_accuracy': final_val_top3_accuracy,
            'num_classes': num_classes,
            'class_names': class_names
        }
        
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
        return {
            'status': 'error',
            'message': str(e)
        }

if __name__ == "__main__":
    print("🌱 Comprehensive Plant Disease Detection Model Training")
    print("=" * 60)
    
    # Check if dataset exists
    data_dir = Path("datasets/plantvillage_organized")
    if not data_dir.exists():
        print("❌ Error: PlantVillage organized dataset not found!")
        print("   Please run organize_plantvillage.py first")
        exit(1)
    
    # Start training
    results = train_comprehensive_model()
    
    if results['status'] == 'success':
        print(f"\n✅ Training completed successfully!")
        print(f"🎯 Final accuracy: {results['accuracy']:.4f}")
        print(f"🎯 Top-3 accuracy: {results['top3_accuracy']:.4f}")
        print(f"📁 Model saved to: {results['model_path']}")
        print(f"🏷️ Number of classes: {results['num_classes']}")
    else:
        print(f"\n❌ Training failed: {results['message']}")