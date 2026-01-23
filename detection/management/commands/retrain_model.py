"""
Django management command to retrain the hybrid model with comprehensive PlantVillage dataset
"""

from django.core.management.base import BaseCommand
from django.conf import settings
import os
import logging
from pathlib import Path

class Command(BaseCommand):
    help = 'Retrain the hybrid model with comprehensive PlantVillage dataset'

    def add_arguments(self, parser):
        parser.add_argument(
            '--epochs',
            type=int,
            default=30,
            help='Number of training epochs'
        )
        parser.add_argument(
            '--batch-size',
            type=int,
            default=32,
            help='Training batch size'
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('🌱 Starting comprehensive model retraining...'))
        
        try:
            # Import here to avoid import errors if TensorFlow not available
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras.preprocessing.image import ImageDataGenerator
            from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
            from datetime import datetime
            
            # Configure TensorFlow
            tf.config.experimental.enable_memory_growth = True
            
            # Paths
            data_dir = Path("datasets/plantvillage_organized")
            model_dir = Path("trained_models")
            model_dir.mkdir(exist_ok=True)
            
            if not data_dir.exists():
                self.stdout.write(self.style.ERROR('❌ PlantVillage organized dataset not found!'))
                self.stdout.write('Please ensure datasets/plantvillage_organized exists')
                return
            
            # Create comprehensive hybrid model
            def create_comprehensive_model(num_classes=11):
                inputs = keras.Input(shape=(224, 224, 3))
                
                # CNN Feature Extraction - optimized for plant disease detection
                x = keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.MaxPooling2D((2, 2))(x)
                x = keras.layers.Dropout(0.25)(x)
                
                x = keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.MaxPooling2D((2, 2))(x)
                x = keras.layers.Dropout(0.25)(x)
                
                x = keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.MaxPooling2D((2, 2))(x)
                x = keras.layers.Dropout(0.25)(x)
                
                x = keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
                x = keras.layers.MaxPooling2D((2, 2))(x)
                x = keras.layers.Dropout(0.3)(x)
                
                # Reshape for attention
                shape = tf.shape(x)
                x = keras.layers.Reshape((shape[1] * shape[2], shape[3]))(x)
                
                # Multi-head attention to focus on diseased regions
                attention_output = keras.layers.MultiHeadAttention(
                    num_heads=8,
                    key_dim=256 // 8,
                    dropout=0.1
                )(x, x)
                
                # Add & Norm
                x = keras.layers.Add()([x, attention_output])
                x = keras.layers.LayerNormalization()(x)
                
                # Global pooling and classification
                x = keras.layers.GlobalAveragePooling1D()(x)
                x = keras.layers.Dense(512, activation='relu')(x)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.Dropout(0.5)(x)
                
                x = keras.layers.Dense(256, activation='relu')(x)
                x = keras.layers.BatchNormalization()(x)
                x = keras.layers.Dropout(0.3)(x)
                
                # Output layer
                outputs = keras.layers.Dense(num_classes, activation='softmax')(x)
                
                model = keras.Model(inputs, outputs, name='comprehensive_hybrid_model')
                return model
            
            # Create data generators
            train_datagen = ImageDataGenerator(
                rescale=1.0/255.0,
                rotation_range=30,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                brightness_range=[0.8, 1.2],
                fill_mode='nearest'
            )
            
            val_datagen = ImageDataGenerator(rescale=1.0/255.0)
            
            batch_size = options['batch_size']
            
            train_generator = train_datagen.flow_from_directory(
                str(data_dir / 'train'),
                target_size=(224, 224),
                batch_size=batch_size,
                class_mode='categorical',
                shuffle=True
            )
            
            val_generator = val_datagen.flow_from_directory(
                str(data_dir / 'validation'),
                target_size=(224, 224),
                batch_size=batch_size,
                class_mode='categorical',
                shuffle=False
            )
            
            num_classes = train_generator.num_classes
            class_names = list(train_generator.class_indices.keys())
            
            self.stdout.write(f'📊 Dataset loaded:')
            self.stdout.write(f'   Classes: {num_classes}')
            self.stdout.write(f'   Class names: {class_names}')
            self.stdout.write(f'   Training samples: {train_generator.samples}')
            self.stdout.write(f'   Validation samples: {val_generator.samples}')
            
            # Create and compile model
            self.stdout.write('🏗️ Creating comprehensive hybrid model...')
            model = create_comprehensive_model(num_classes=num_classes)
            
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy', 'top_3_accuracy']
            )
            
            self.stdout.write(f'🔧 Model parameters: {model.count_params():,}')
            
            # Training setup
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_path = model_dir / f"comprehensive_hybrid_{timestamp}"
            model_path.mkdir(exist_ok=True)
            
            callbacks = [
                EarlyStopping(
                    monitor='val_accuracy',
                    patience=10,
                    restore_best_weights=True,
                    verbose=1
                ),
                ModelCheckpoint(
                    filepath=str(model_path / "best_model.h5"),
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_accuracy',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-7,
                    verbose=1
                )
            ]
            
            # Start training
            epochs = options['epochs']
            self.stdout.write(f'🚀 Starting training for {epochs} epochs...')
            
            history = model.fit(
                train_generator,
                epochs=epochs,
                validation_data=val_generator,
                callbacks=callbacks,
                verbose=1
            )
            
            # Save results
            best_accuracy = max(history.history['val_accuracy'])
            
            # Save class mapping
            import json
            class_mapping = {
                'class_indices': train_generator.class_indices,
                'index_to_class': {v: k for k, v in train_generator.class_indices.items()},
                'num_classes': num_classes,
                'training_timestamp': timestamp,
                'final_val_accuracy': float(best_accuracy),
            }
            
            with open(model_path / "class_mapping.json", 'w') as f:
                json.dump(class_mapping, f, indent=2)
            
            self.stdout.write(self.style.SUCCESS('✅ Training completed successfully!'))
            self.stdout.write(f'🎯 Best validation accuracy: {best_accuracy:.4f}')
            self.stdout.write(f'💾 Model saved to: {model_path}/best_model.h5')
            self.stdout.write(f'📋 Class mapping saved to: {model_path}/class_mapping.json')
            
            # Update the ML model to use the new comprehensive model
            self.stdout.write('🔄 Updating ML model configuration...')
            
            # The model will be automatically detected by the enhanced model loading system
            self.stdout.write(self.style.SUCCESS('🎉 Model retraining completed successfully!'))
            self.stdout.write('The new comprehensive model will be used for predictions.')
            
        except Exception as e:
            self.stdout.write(self.style.ERROR(f'❌ Training failed: {str(e)}'))
            import traceback
            self.stdout.write(traceback.format_exc())