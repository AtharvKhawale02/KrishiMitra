"""
Advanced Hybrid CNN + Transformer + Attention Model Training
for Multi-Crop Leaf Disease Detection

Supported Crops:
- Corn (Maize)
- Soybean
- Strawberry
- Bell Pepper
- Potato
- Grape
- Orange
- Tomato

This script trains a state-of-the-art hybrid model combining:
1. CNN for local feature extraction (lesions, spots, textures)
2. Transformer encoder for global spatial relationships
3. Multi-head attention for disease region highlighting
4. Advanced data augmentation and preprocessing
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import shutil

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU configured: {len(gpus)} device(s)")
    except RuntimeError as e:
        print(f"⚠️ GPU setup error: {e}")

# Class mapping for 8 crop types
CROP_CLASSES = {
    'Corn_(Maize)': ['Healthy', 'Common_Rust', 'Gray_Leaf_Spot', 'Northern_Leaf_Blight'],
    'Soybean': ['Healthy', 'Bacterial_Blight', 'Caterpillar', 'Diabrotica_Speciosa', 'Downy_Mildew'],
    'Strawberry': ['Healthy', 'Leaf_Scorch', 'Angular_Leafspot'],
    'Bell_Pepper': ['Healthy', 'Bacterial_Spot'],
    'Potato': ['Healthy', 'Early_Blight', 'Late_Blight'],
    'Grape': ['Healthy', 'Black_Rot', 'Esca', 'Leaf_Blight'],
    'Orange': ['Healthy', 'Haunglongbing_(Citrus_Greening)'],
    'Tomato': ['Healthy', 'Bacterial_Spot', 'Early_Blight', 'Late_Blight', 
               'Leaf_Mold', 'Septoria_Leaf_Spot', 'Spider_Mites', 'Target_Spot',
               'Mosaic_Virus', 'Yellow_Leaf_Curl_Virus']
}


class MultiHeadSelfAttention(layers.Layer):
    """Multi-head self-attention mechanism for disease region highlighting."""
    
    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}")
        
        self.projection_dim = embed_dim // num_heads
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.combine_heads = layers.Dense(embed_dim)

    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights

    def separate_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        
        attention, weights = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        output = self.combine_heads(concat_attention)
        return output


class TransformerBlock(layers.Layer):
    """Transformer encoder block for capturing global dependencies."""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=None):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


class PatchEmbedding(layers.Layer):
    """Convert CNN feature maps into patches for transformer processing."""
    
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.projection = layers.Dense(embed_dim)
        self.position_embedding = layers.Embedding(input_dim=500, output_dim=embed_dim)

    def call(self, feature_map):
        batch_size = tf.shape(feature_map)[0]
        patches = tf.reshape(feature_map, [batch_size, -1, tf.shape(feature_map)[-1]])
        encoded = self.projection(patches)
        positions = tf.range(start=0, limit=tf.shape(patches)[1], delta=1)
        encoded += self.position_embedding(positions)
        return encoded


def create_advanced_hybrid_model(input_shape=(224, 224, 3), num_classes=30, 
                                 embed_dim=256, num_heads=8, ff_dim=512):
    """
    Create Advanced Hybrid CNN + Transformer + Attention Model.
    
    Args:
        input_shape: Input image dimensions (224, 224, 3)
        num_classes: Total number of disease classes across all crops
        embed_dim: Transformer embedding dimension
        num_heads: Number of attention heads
        ff_dim: Feed-forward network dimension
    
    Returns:
        Compiled Keras model
    """
    
    inputs = layers.Input(shape=input_shape, name='input_image')
    
    # ===== CNN FEATURE EXTRACTION =====
    # Block 1: Initial features
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1_1')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = layers.Dropout(0.2)(x)
    
    # Block 2: Deeper features
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_1')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 3: High-level features
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_1')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), name='pool3')(x)
    x = layers.Dropout(0.3)(x)
    
    # Block 4: Abstract features
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_1')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_2')(x)
    x = layers.BatchNormalization()(x)
    cnn_features = layers.MaxPooling2D((2, 2), name='pool4')(x)
    
    # ===== PATCH EMBEDDING =====
    patch_embed = PatchEmbedding(embed_dim=embed_dim)
    encoded_patches = patch_embed(cnn_features)
    
    # ===== TRANSFORMER ENCODER =====
    transformer1 = TransformerBlock(embed_dim, num_heads, ff_dim, rate=0.1)
    encoded_patches = transformer1(encoded_patches)
    
    transformer2 = TransformerBlock(embed_dim, num_heads, ff_dim, rate=0.1)
    encoded_patches = transformer2(encoded_patches)
    
    # ===== ATTENTION POOLING =====
    attention_scores = layers.Dense(1, name='attention_scores')(encoded_patches)
    attention_scores = layers.Reshape((-1,))(attention_scores)
    attention_weights = layers.Softmax(name='attention_weights')(attention_scores)
    attention_weights = layers.Reshape((-1, 1))(attention_weights)
    attention_output = layers.Multiply(name='attention_output')([encoded_patches, attention_weights])
    
    # Global pooling
    representation = layers.GlobalAveragePooling1D(name='global_pool')(attention_output)
    
    # ===== CLASSIFICATION HEAD =====
    x = layers.Dense(512, activation='relu', name='fc1')(representation)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    x = layers.Dense(256, activation='relu', name='fc2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name='disease_prediction')(x)
    
    model = keras.Model(inputs, outputs, name='Advanced_Hybrid_Model')
    
    return model


def prepare_dataset_structure():
    """
    Prepare dataset structure for 8 crop types.
    Returns the dataset path and number of classes.
    """
    base_dir = Path('datasets/multi_crop_dataset')
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # Create train, validation, test directories
    for split in ['train', 'validation', 'test']:
        split_dir = base_dir / split
        split_dir.mkdir(exist_ok=True)
        
        # Create class directories for each crop
        for crop, diseases in CROP_CLASSES.items():
            for disease in diseases:
                class_name = f"{crop}_{disease}"
                (split_dir / class_name).mkdir(parents=True, exist_ok=True)
    
    # Count total classes
    total_classes = sum(len(diseases) for diseases in CROP_CLASSES.values())
    
    print(f"\n📁 Dataset structure created:")
    print(f"   Location: {base_dir}")
    print(f"   Crops: {len(CROP_CLASSES)}")
    print(f"   Total classes: {total_classes}")
    for crop, diseases in CROP_CLASSES.items():
        print(f"   - {crop}: {len(diseases)} classes")
    
    return str(base_dir), total_classes


def create_data_generators(data_dir, batch_size=16):
    """Create data generators with advanced augmentation."""
    
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest',
        brightness_range=[0.8, 1.2]
    )
    
    val_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    train_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        os.path.join(data_dir, 'validation'),
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_gen, val_gen


def train_model():
    """Main training function."""
    
    print("="*70)
    print("🌱 Advanced Hybrid Model Training - Multi-Crop Disease Detection")
    print("="*70)
    
    # Prepare dataset
    data_dir, num_classes = prepare_dataset_structure()
    
    # Check if we have data
    train_dir = Path(data_dir) / 'train'
    total_images = sum(1 for _ in train_dir.rglob('*.jpg')) + \
                   sum(1 for _ in train_dir.rglob('*.png')) + \
                   sum(1 for _ in train_dir.rglob('*.jpeg'))
    
    if total_images == 0:
        print("\n⚠️  No training images found!")
        print("Please add images to the dataset directories:")
        print(f"   {data_dir}/train/[Crop]_[Disease]/")
        print("\nCreating a demo model for now...")
        num_classes = 30  # Expected total classes
    else:
        print(f"\n✅ Found {total_images} training images")
    
    # Create model
    print("\n🏗️  Building Advanced Hybrid Model...")
    model = create_advanced_hybrid_model(
        input_shape=(224, 224, 3),
        num_classes=num_classes,
        embed_dim=256,
        num_heads=8,
        ff_dim=512
    )
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_accuracy')]
    )
    
    print(f"\n📊 Model Summary:")
    print(f"   Total parameters: {model.count_params():,}")
    print(f"   Output classes: {num_classes}")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(f'trained_models/advanced_hybrid_{timestamp}')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if total_images > 0:
        # Create data generators
        train_gen, val_gen = create_data_generators(data_dir, batch_size=16)
        
        # Callbacks
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                str(output_dir / 'best_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.CSVLogger(
                str(output_dir / 'training_log.csv')
            )
        ]
        
        # Train model
        print("\n🚀 Starting training...")
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=100,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"\n✅ Training completed!")
        print(f"   Best model saved to: {output_dir / 'best_model.h5'}")
        
    else:
        # Save untrained model
        model.save(str(output_dir / 'model_architecture.h5'))
        print(f"\n💾 Model architecture saved to: {output_dir / 'model_architecture.h5'}")
    
    # Save model info
    model_info = {
        'timestamp': timestamp,
        'num_classes': num_classes,
        'crops': list(CROP_CLASSES.keys()),
        'total_parameters': int(model.count_params()),
        'input_shape': [224, 224, 3],
        'embed_dim': 256,
        'num_heads': 8,
        'ff_dim': 512,
        'model_type': 'advanced_hybrid_cnn_transformer_attention'
    }
    
    with open(output_dir / 'model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    # Copy best model to detection folder
    if total_images > 0:
        best_model_path = output_dir / 'best_model.h5'
        if best_model_path.exists():
            shutil.copy(best_model_path, 'detection/best_hybrid.h5')
            print(f"\n🎯 Model deployed to: detection/best_hybrid.h5")
            print("   The dummy model has been replaced!")
    else:
        model.save('detection/best_hybrid.h5')
        print(f"\n🎯 Architecture deployed to: detection/best_hybrid.h5")
        print("   (Untrained - please add training data and retrain)")
    
    # Update model info in detection folder
    with open('detection/model_info.json', 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("\n" + "="*70)
    print("✨ Process Complete!")
    print("="*70)
    print("\nNext steps:")
    if total_images == 0:
        print("1. Add training images to dataset directories")
        print("2. Run this script again to train the model")
        print("3. The trained model will automatically replace the dummy model")
    else:
        print("1. Test the model with new leaf images")
        print("2. Monitor performance and retrain if needed")
        print("3. The model is ready for production use!")
    
    return model, output_dir


if __name__ == '__main__':
    model, output_dir = train_model()
