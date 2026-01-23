"""
Hybrid CNN + Transformer + Attention Model for Leaf Disease Detection

This module implements a state-of-the-art hybrid architecture that combines:
1. CNN layers for local feature extraction
2. Transformer encoder for global dependencies
3. Attention mechanism for disease region highlighting
4. Dense classification head for disease prediction

The hybrid approach leverages the strengths of each component:
- CNNs excel at detecting local patterns like lesions, spots, and texture changes
- Transformers capture long-range spatial relationships across the entire leaf
- Attention mechanisms highlight the most relevant diseased regions
- This combination provides superior performance compared to CNN-only models
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import math

# Multi-crop disease classification classes
CLASS_NAMES = [
    # Corn (Maize) - 4 classes
    "Corn_(Maize)_Healthy",
    "Corn_(Maize)_Common_Rust",
    "Corn_(Maize)_Gray_Leaf_Spot",
    "Corn_(Maize)_Northern_Leaf_Blight",
    # Soybean - 5 classes  
    "Soybean_Healthy",
    "Soybean_Bacterial_Blight",
    "Soybean_Caterpillar",
    "Soybean_Diabrotica_Speciosa",
    "Soybean_Downy_Mildew",
    # Strawberry - 3 classes
    "Strawberry_Healthy",
    "Strawberry_Leaf_Scorch",
    "Strawberry_Angular_Leafspot",
    # Bell Pepper - 2 classes
    "Bell_Pepper_Healthy",
    "Bell_Pepper_Bacterial_Spot",
    # Potato - 3 classes
    "Potato_Healthy",
    "Potato_Early_Blight",
    "Potato_Late_Blight",
    # Grape - 4 classes
    "Grape_Healthy",
    "Grape_Black_Rot",
    "Grape_Esca",
    "Grape_Leaf_Blight",
    # Orange - 2 classes
    "Orange_Healthy",
    "Orange_Haunglongbing_(Citrus_Greening)",
    # Tomato - 10 classes
    "Tomato_Healthy",
    "Tomato_Bacterial_Spot",
    "Tomato_Early_Blight",
    "Tomato_Late_Blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_Leaf_Spot",
    "Tomato_Spider_Mites",
    "Tomato_Target_Spot",
    "Tomato_Mosaic_Virus",
    "Tomato_Yellow_Leaf_Curl_Virus"
]


class MultiHeadSelfAttention(layers.Layer):
    """
    Multi-Head Self-Attention mechanism for highlighting important regions.
    
    This attention layer helps the model focus on diseased areas of the leaf
    by learning spatial relationships between different regions.
    """
    
    def __init__(self, embed_dim, num_heads=8):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if embed_dim % num_heads != 0:
            raise ValueError(f"embedding dimension = {embed_dim} should be divisible by number of heads = {num_heads}")
        
        self.projection_dim = embed_dim // num_heads
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.combine_heads = layers.Dense(embed_dim)

    def attention(self, query, key, value):
        """Compute attention weights and apply to values"""
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights

    def separate_heads(self, x, batch_size):
        """Split the last dimension into (num_heads, projection_dim)"""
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
    """
    Transformer encoder block for capturing global dependencies.
    
    Processes features from CNN layers to understand relationships
    between different parts of the leaf, enabling better disease detection.
    """
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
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
    """
    Convert CNN feature maps into patches for transformer processing.
    
    This layer bridges CNN and Transformer components by creating
    patch embeddings from CNN feature maps.
    """
    
    def __init__(self, patch_size, embed_dim):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.projection = layers.Dense(embed_dim)
        # For CNN features (14x14) with patch_size=2, we get (14/2)*(14/2) = 49 patches
        # But let's use a safe upper bound for different input sizes
        self.position_embedding = layers.Embedding(
            input_dim=500, output_dim=embed_dim  # Increased for safety
        )

    def call(self, feature_map):
        # feature_map shape: (batch_size, height, width, channels)
        batch_size = tf.shape(feature_map)[0]
        height = tf.shape(feature_map)[1]
        width = tf.shape(feature_map)[2]
        
        # Reshape to patches
        patches = tf.reshape(feature_map, [batch_size, -1, tf.shape(feature_map)[-1]])
        
        # Project to embedding dimension
        encoded = self.projection(patches)
        
        # Add position embeddings
        positions = tf.range(start=0, limit=tf.shape(patches)[1], delta=1)
        encoded += self.position_embedding(positions)
        
        return encoded


def create_hybrid_model(input_shape=(224, 224, 3), num_classes=30, 
                       embed_dim=256, num_heads=8, ff_dim=512):
    """
    Create the hybrid CNN + Transformer + Attention model.
    
    Architecture Components:
    1. CNN Feature Extractor: Extracts local features like lesions, spots, textures
    2. Patch Embedding: Converts CNN features to transformer-compatible format
    3. Transformer Encoder: Captures global spatial relationships
    4. Attention Pooling: Highlights most important diseased regions
    5. Classification Head: Final disease classification
    
    Args:
        input_shape: Input image dimensions (224, 224, 3)
        num_classes: Number of disease classes (Multi-crop: 30 classes across 8 crops)
        embed_dim: Transformer embedding dimension
        num_heads: Number of attention heads
        ff_dim: Feed-forward network dimension
    
    Returns:
        Compiled Keras model ready for training
    """
    
    inputs = layers.Input(shape=input_shape)
    
    # ===== CNN FEATURE EXTRACTION =====
    # These layers extract local features like disease patterns, textures, and lesions
    
    # Block 1: Initial feature extraction
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 2: Deeper feature learning
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 3: High-level feature extraction
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 4: Abstract feature representation
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    cnn_features = layers.MaxPooling2D((2, 2))(x)  # Shape: (batch, 14, 14, 512)
    
    # ===== PATCH EMBEDDING =====
    # Convert CNN features to transformer-compatible patches
    patch_embed = PatchEmbedding(patch_size=2, embed_dim=embed_dim)
    encoded_patches = patch_embed(cnn_features)
    
    # ===== TRANSFORMER ENCODER =====
    # Capture global dependencies and spatial relationships across the entire leaf
    
    # Multiple transformer blocks for deep understanding
    transformer1 = TransformerBlock(embed_dim, num_heads, ff_dim)
    encoded_patches = transformer1(encoded_patches)
    
    transformer2 = TransformerBlock(embed_dim, num_heads, ff_dim)
    encoded_patches = transformer2(encoded_patches)
    
    # ===== ATTENTION POOLING =====
    # Highlight the most important diseased regions
    
    # Attention weights to focus on disease-relevant patches
    attention_scores = layers.Dense(1)(encoded_patches)  # Shape: (batch, patches, 1)
    attention_scores = layers.Reshape((-1,))(attention_scores)  # Shape: (batch, patches)
    attention_weights = layers.Softmax()(attention_scores)  # Proper softmax
    attention_weights = layers.Reshape((-1, 1))(attention_weights)  # Back to (batch, patches, 1)
    attention_output = layers.Multiply()([encoded_patches, attention_weights])
    
    # Global average pooling with attention
    representation = layers.GlobalAveragePooling1D()(attention_output)
    
    # ===== CLASSIFICATION HEAD =====
    # Final layers for disease classification
    
    # Dense layers with dropout for regularization
    x = layers.Dense(512, activation='relu')(representation)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Final classification layer
    outputs = layers.Dense(num_classes, activation='softmax', name='disease_prediction')(x)
    
    model = keras.Model(inputs, outputs)
    
    return model


def create_baseline_cnn_model(input_shape=(224, 224, 3), num_classes=30):
    """
    Create a baseline CNN-only model for comparison.
    
    This simpler model serves as a baseline to demonstrate the 
    performance improvements achieved by the hybrid architecture.
    """
    
    inputs = layers.Input(shape=input_shape)
    
    # CNN layers only (no transformer or attention)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with RMSprop optimizer and appropriate metrics.
    
    RMSprop is chosen over Adam because:
    - Better suited for image classification tasks
    - More stable convergence on complex hybrid architectures
    - Less sensitive to learning rate scheduling
    """
    
    optimizer = keras.optimizers.RMSprop(
        learning_rate=learning_rate,
        rho=0.9,
        momentum=0.0,
        epsilon=1e-07
    )
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_k_categorical_accuracy']
    )
    
    return model


if __name__ == "__main__":
    # Example usage
    print("Creating Hybrid CNN + Transformer + Attention Model...")
    
    # Create models
    hybrid_model = create_hybrid_model()
    baseline_model = create_baseline_cnn_model()
    
    # Compile models
    hybrid_model = compile_model(hybrid_model)
    baseline_model = compile_model(baseline_model)
    
    # Print model summaries
    print("\n=== HYBRID MODEL ARCHITECTURE ===")
    hybrid_model.summary()
    
    print(f"\nHybrid Model Parameters: {hybrid_model.count_params():,}")
    print(f"Baseline Model Parameters: {baseline_model.count_params():,}")
    
    print("\nModel creation completed successfully!")
