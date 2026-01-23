"""
Simple Hybrid Model Training Script - Stable Version

This script creates and trains a simplified hybrid model that can
complete training successfully and replace the dummy model.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TensorFlow warnings

import tensorflow as tf
import numpy as np
from pathlib import Path
from datetime import datetime
import json

# Set memory growth for GPU (if available)
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU setup error: {e}")

def create_simple_hybrid_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Create a simplified hybrid model that's stable and trains quickly.
    
    This model combines:
    - CNN for feature extraction
    - Global average pooling with attention
    - Dense layers for classification
    """
    
    inputs = tf.keras.layers.Input(shape=input_shape)
    
    # CNN Feature Extraction
    x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    
    x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    
    x = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    
    # Simplified Attention Mechanism
    # Calculate attention weights
    attention = tf.keras.layers.Conv2D(1, (1, 1), activation='sigmoid')(x)
    
    # Apply attention to features
    attended_features = tf.keras.layers.Multiply()([x, attention])
    
    # Global pooling
    x = tf.keras.layers.GlobalAveragePooling2D()(attended_features)
    
    # Classification head
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs, name="simple_hybrid_model")
    
    return model

def create_data_generators():
    """Create data generators with appropriate preprocessing."""
    
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    data_dir = "datasets/combined_training"
    
    train_gen = datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(224, 224),
        batch_size=8,  # Small batch size for stability
        class_mode='categorical',
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        os.path.join(data_dir, 'validation'),
        target_size=(224, 224),
        batch_size=8,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_gen, val_gen

def train_model():
    """Train the hybrid model."""
    
    print("🚀 Starting Simple Hybrid Model Training...")
    
    # Create model
    print("🏗️ Creating model...")
    model = create_simple_hybrid_model()
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"📊 Model Summary:")
    print(f"   Total Parameters: {model.count_params():,}")
    model.summary()
    
    # Create data generators
    print("📁 Creating data generators...")
    train_gen, val_gen = create_data_generators()
    
    print(f"📈 Dataset Info:")
    print(f"   Training samples: {train_gen.samples}")
    print(f"   Validation samples: {val_gen.samples}")
    print(f"   Classes: {list(train_gen.class_indices.keys())}")
    
    # Create callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = Path("trained_models") / f"simple_hybrid_{timestamp}"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_dir / "best_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train model
    print("🎯 Starting training...")
    try:
        history = model.fit(
            train_gen,
            epochs=10,  # Reduced epochs for quick training
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Get training results
        best_acc = max(history.history['val_accuracy'])
        final_acc = history.history['val_accuracy'][-1]
        
        print(f"\\n✅ Training completed!")
        print(f"   Best validation accuracy: {best_acc:.4f}")
        print(f"   Final validation accuracy: {final_acc:.4f}")
        
        # Save the model to detection directory
        detection_model_path = Path("detection/best_hybrid.h5")
        model.save(str(detection_model_path))
        
        print(f"\\n🔄 Model saved to: {detection_model_path}")
        print("✅ Dummy model has been replaced with trained hybrid model!")
        
        # Save training info
        training_info = {
            "model_type": "simple_hybrid",
            "timestamp": timestamp,
            "best_accuracy": float(best_acc),
            "final_accuracy": float(final_acc),
            "epochs_trained": len(history.history['accuracy']),
            "parameters": model.count_params(),
            "class_indices": train_gen.class_indices
        }
        
        with open(model_dir / "training_info.json", 'w') as f:
            json.dump(training_info, f, indent=2)
        
        return training_info
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None

def test_trained_model():
    """Test if the trained model can be loaded and used."""
    
    try:
        print("\\n🧪 Testing trained model...")
        
        # Try to load the model
        model_path = "detection/best_hybrid.h5"
        if Path(model_path).exists():
            model = tf.keras.models.load_model(model_path)
            
            # Test with dummy data
            test_input = np.random.random((1, 224, 224, 3))
            prediction = model.predict(test_input, verbose=0)
            
            class_names = ["Healthy", "Citrus_Canker", "Rust", "Mosaic"]
            predicted_class = class_names[np.argmax(prediction)]
            confidence = np.max(prediction) * 100
            
            print(f"✅ Model test successful!")
            print(f"   Test prediction: {predicted_class} ({confidence:.1f}% confidence)")
            
            return True
        else:
            print(f"❌ Model file not found: {model_path}")
            return False
            
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("🚀 SIMPLE HYBRID MODEL TRAINING")
    print("="*60)
    
    # Train the model
    results = train_model()
    
    if results:
        print("\\n" + "="*50)
        print("🎊 TRAINING SUCCESSFUL!")
        print("="*50)
        
        # Test the model
        if test_trained_model():
            print("\\n🎉 Your application now uses a trained hybrid model!")
            print("🔄 The dummy model has been successfully replaced.")
        
    else:
        print("\\n❌ Training failed. Please check the error messages above.")