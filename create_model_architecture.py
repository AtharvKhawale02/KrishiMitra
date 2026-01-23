"""
Quick Model Architecture Generator
Creates the Hybrid CNN+Transformer+Attention model architecture and saves it.
This replaces the dummy model with a real architecture ready for training.
"""

import sys
import os

# Add detection module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'detection'))

try:
    import tensorflow as tf
    from tensorflow import keras
    print("✅ TensorFlow imported successfully")
    print(f"   Version: {tf.__version__}")
    
    # Import the hybrid model
    from detection.model_hybrid import create_hybrid_model, CLASS_NAMES
    
    print("\n🏗️  Creating Advanced Hybrid Model Architecture...")
    print(f"   Crops supported: 8")
    print(f"   Total classes: {len(CLASS_NAMES)}")
    
    # Create the model
    model = create_hybrid_model(
        input_shape=(224, 224, 3),
        num_classes=len(CLASS_NAMES),
        embed_dim=256,
        num_heads=8,
        ff_dim=512
    )
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_accuracy')]
    )
    
    print(f"\n📊 Model Summary:")
    print(f"   Total parameters: {model.count_params():,}")
    print(f"   Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")
    
    # Save the model architecture
    output_path = 'detection/best_hybrid.h5'
    model.save(output_path)
    
    print(f"\n💾 Model saved to: {output_path}")
    print("\n✨ Model architecture created successfully!")
    print("\n📝 Model Details:")
    for i, class_name in enumerate(CLASS_NAMES, 1):
        crop = class_name.split('_')[0]
        disease = '_'.join(class_name.split('_')[1:])
        print(f"   {i:2d}. {crop:15s} - {disease}")
    
    print("\n" + "="*70)
    print("🎯 Dummy model has been replaced with Hybrid architecture!")
    print("="*70)
    print("\nNext Steps:")
    print("1. Add training images to dataset directories")
    print("2. Run train_advanced_hybrid.py to train the model")
    print("3. The trained weights will update the model automatically")
    
except ImportError as e:
    print(f"\n⚠️  Required packages not available: {e}")
    print("\nCreating model info without TensorFlow...")
    
    # At least update the model info
    import json
    
    model_info = {
        "model_name": "Advanced Hybrid CNN+Transformer+Attention",
        "model_type": "hybrid_cnn_transformer_attention",
        "version": "2.0.0",
        "status": "Architecture Defined - TensorFlow Required for Implementation",
        "note": "Install TensorFlow to build and train this model"
    }
    
    with open('detection/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("✅ Model information updated")
    print("⚠️  Please install TensorFlow to create the actual model")
