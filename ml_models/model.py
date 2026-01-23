"""
Hybrid Deep Learning Model Architecture

This module defines the state-of-the-art Hybrid CNN + Transformer + Attention model
for plant leaf disease detection. The architecture combines the strengths of:

1. Convolutional Neural Networks (CNNs) - Local feature extraction
2. Transformer Encoders - Global spatial relationships  
3. Attention Mechanisms - Disease region highlighting
4. Advanced Preprocessing - Quality enhancement and normalization

The hybrid approach provides superior performance compared to traditional CNN-only
models by leveraging multiple complementary learning mechanisms.

Architecture Components:
- CNN Feature Extractor: Detects local patterns (lesions, spots, textures)
- Patch Embedding: Converts CNN features to transformer format
- Transformer Encoder: Captures global dependencies across leaf regions
- Multi-Head Attention: Highlights most relevant diseased areas
- Classification Head: Final disease prediction with confidence scores

This architecture is specifically optimized for the PlantVillage dataset with
comprehensive 10-class disease classification.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import math
from typing import Tuple, Optional


class MultiHeadSelfAttention(layers.Layer):
    """
    Multi-Head Self-Attention mechanism for disease region highlighting.
    
    This attention layer helps the model focus on diseased areas by learning
    spatial relationships between different regions of the leaf. It uses
    multiple attention heads to capture diverse types of disease patterns.
    
    Key Features:
    - Multiple attention heads for diverse pattern recognition
    - Scaled dot-product attention for efficient computation
    - Learnable query, key, and value transformations
    - Residual connections for stable training
    """
    
    def __init__(self, embed_dim: int, num_heads: int = 8, **kwargs):
        super(MultiHeadSelfAttention, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        if embed_dim % num_heads != 0:
            raise ValueError(f"Embedding dimension {embed_dim} must be divisible by number of heads {num_heads}")
        
        self.projection_dim = embed_dim // num_heads
        self.query_dense = layers.Dense(embed_dim, name='query')
        self.key_dense = layers.Dense(embed_dim, name='key')
        self.value_dense = layers.Dense(embed_dim, name='value')
        self.combine_heads = layers.Dense(embed_dim, name='output')
    
    def attention(self, query, key, value):
        """Compute scaled dot-product attention"""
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
    
    def call(self, inputs, training=None):
        batch_size = tf.shape(inputs)[0]
        
        # Linear transformations
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        # Separate heads
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        
        # Apply attention
        attention, weights = self.attention(query, key, value)
        
        # Concatenate heads
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        
        # Final linear transformation
        output = self.combine_heads(concat_attention)
        return output
    
    def get_config(self):
        config = super(MultiHeadSelfAttention, self).get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
        })
        return config


class TransformerBlock(layers.Layer):
    """
    Transformer encoder block for capturing global spatial relationships.
    
    This block processes features from CNN layers to understand relationships
    between different parts of the leaf, enabling better disease detection
    across the entire leaf surface.
    
    Architecture:
    - Multi-head self-attention for spatial relationships
    - Feed-forward network for feature refinement
    - Layer normalization for stable training
    - Residual connections for gradient flow
    - Dropout for regularization
    """
    
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, 
                 dropout_rate: float = 0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        self.att = MultiHeadSelfAttention(embed_dim, num_heads, name='attention')
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu", name='ff_dense_1'),
            layers.Dense(embed_dim, name='ff_dense_2'),
        ], name='feed_forward')
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6, name='norm_1')
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6, name='norm_2')
        self.dropout1 = layers.Dropout(dropout_rate, name='dropout_1')
        self.dropout2 = layers.Dropout(dropout_rate, name='dropout_2')
    
    def call(self, inputs, training=None):
        # Self-attention with residual connection
        attn_output = self.att(inputs, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        
        # Feed-forward with residual connection
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        output = self.layernorm2(out1 + ffn_output)
        
        return output
    
    def get_config(self):
        config = super(TransformerBlock, self).get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'dropout_rate': self.dropout_rate,
        })
        return config


class PatchEmbedding(layers.Layer):
    """
    Convert CNN feature maps into patch embeddings for transformer processing.
    
    This layer bridges CNN and Transformer components by creating patch
    embeddings from CNN feature maps, enabling the transformer to process
    spatial relationships across different regions of the leaf.
    
    Features:
    - Learnable linear projection to embedding dimension
    - Positional embeddings for spatial awareness
    - Flexible patch size configuration
    - Batch processing support
    """
    
    def __init__(self, patch_size: int, embed_dim: int, **kwargs):
        super(PatchEmbedding, self).__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        self.projection = layers.Dense(embed_dim, name='projection')
        # Use a large enough position embedding table
        self.position_embedding = layers.Embedding(
            input_dim=1000, output_dim=embed_dim, name='position_embedding'
        )
    
    def call(self, feature_map):
        # feature_map shape: (batch_size, height, width, channels)
        batch_size = tf.shape(feature_map)[0]
        
        # Reshape to patches: (batch_size, num_patches, channels)
        patches = tf.reshape(feature_map, [batch_size, -1, tf.shape(feature_map)[-1]])
        
        # Project to embedding dimension
        encoded = self.projection(patches)
        
        # Add positional embeddings
        num_patches = tf.shape(patches)[1]
        positions = tf.range(start=0, limit=num_patches, delta=1)
        encoded += self.position_embedding(positions)
        
        return encoded
    
    def get_config(self):
        config = super(PatchEmbedding, self).get_config()
        config.update({
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
        })
        return config


def create_cnn_feature_extractor(input_shape: Tuple[int, int, int]) -> keras.Model:
    """
    Create CNN feature extractor optimized for leaf disease detection.
    
    This CNN component is specifically designed to extract local features
    relevant to plant disease symptoms:
    - Multiple convolutional blocks with increasing depth
    - BatchNormalization for stable training
    - MaxPooling for spatial dimension reduction
    - Dropout for regularization
    - Progressive feature abstraction from edges to disease patterns
    
    Args:
        input_shape: Input image dimensions (height, width, channels)
        
    Returns:
        CNN feature extractor model
    """
    
    inputs = layers.Input(shape=input_shape, name='image_input')
    
    # Block 1: Initial edge and texture detection
    x = layers.Conv2D(64, (3, 3), padding='same', name='conv1_1')(inputs)
    x = layers.BatchNormalization(name='bn1_1')(x)
    x = layers.Activation('relu', name='relu1_1')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', name='conv1_2')(x)
    x = layers.BatchNormalization(name='bn1_2')(x)
    x = layers.Activation('relu', name='relu1_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = layers.Dropout(0.25, name='dropout1')(x)
    
    # Block 2: Basic pattern recognition
    x = layers.Conv2D(128, (3, 3), padding='same', name='conv2_1')(x)
    x = layers.BatchNormalization(name='bn2_1')(x)
    x = layers.Activation('relu', name='relu2_1')(x)
    x = layers.Conv2D(128, (3, 3), padding='same', name='conv2_2')(x)
    x = layers.BatchNormalization(name='bn2_2')(x)
    x = layers.Activation('relu', name='relu2_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = layers.Dropout(0.25, name='dropout2')(x)
    
    # Block 3: Disease-specific feature extraction
    x = layers.Conv2D(256, (3, 3), padding='same', name='conv3_1')(x)
    x = layers.BatchNormalization(name='bn3_1')(x)
    x = layers.Activation('relu', name='relu3_1')(x)
    x = layers.Conv2D(256, (3, 3), padding='same', name='conv3_2')(x)
    x = layers.BatchNormalization(name='bn3_2')(x)
    x = layers.Activation('relu', name='relu3_2')(x)
    x = layers.MaxPooling2D((2, 2), name='pool3')(x)
    x = layers.Dropout(0.25, name='dropout3')(x)
    
    # Block 4: High-level feature abstraction
    x = layers.Conv2D(512, (3, 3), padding='same', name='conv4_1')(x)
    x = layers.BatchNormalization(name='bn4_1')(x)
    x = layers.Activation('relu', name='relu4_1')(x)
    x = layers.Conv2D(512, (3, 3), padding='same', name='conv4_2')(x)
    x = layers.BatchNormalization(name='bn4_2')(x)
    x = layers.Activation('relu', name='relu4_2')(x)
    cnn_features = layers.MaxPooling2D((2, 2), name='cnn_features')(x)
    
    model = keras.Model(inputs, cnn_features, name='cnn_feature_extractor')
    return model


def create_hybrid_model(input_shape: Tuple[int, int, int] = (224, 224, 3), 
                       num_classes: int = 10,
                       embed_dim: int = 256,
                       num_heads: int = 8,
                       ff_dim: int = 512,
                       num_transformer_blocks: int = 2,
                       dropout_rate: float = 0.1) -> keras.Model:
    """
    Create the complete Hybrid CNN + Transformer + Attention model.
    
    This function creates the full hybrid architecture combining:
    1. CNN Feature Extractor - Local pattern detection
    2. Patch Embedding - CNN-to-Transformer bridge
    3. Transformer Blocks - Global relationship modeling
    4. Attention Pooling - Disease region highlighting
    5. Classification Head - Final disease prediction
    
    Architecture Benefits:
    - CNNs excel at detecting local disease patterns (spots, lesions, discoloration)
    - Transformers capture spatial relationships across the entire leaf surface
    - Attention mechanisms highlight the most diagnostically relevant regions
    - Combined approach provides superior accuracy and interpretability
    
    Args:
        input_shape: Input image dimensions (224, 224, 3)
        num_classes: Number of disease classes (10 for comprehensive PlantVillage)
        embed_dim: Transformer embedding dimension
        num_heads: Number of attention heads
        ff_dim: Feed-forward network dimension
        num_transformer_blocks: Number of transformer encoder blocks
        dropout_rate: Dropout rate for regularization
        
    Returns:
        Compiled hybrid model ready for training
    """
    
    print(f"🏗️ Creating Hybrid Model with {num_classes} classes")
    print(f"   CNN Feature Extractor: {input_shape} -> Feature Maps")
    print(f"   Transformer: {embed_dim}d embeddings, {num_heads} heads, {num_transformer_blocks} blocks")
    print(f"   Classification: {num_classes} disease classes")
    
    # Input layer
    inputs = layers.Input(shape=input_shape, name='leaf_image')
    
    # ===== CNN FEATURE EXTRACTION =====
    cnn_extractor = create_cnn_feature_extractor(input_shape)
    cnn_features = cnn_extractor(inputs)  # Shape: (batch, 14, 14, 512)
    
    # ===== PATCH EMBEDDING =====
    # Convert CNN features to transformer patches
    patch_embed = PatchEmbedding(patch_size=2, embed_dim=embed_dim, name='patch_embedding')
    encoded_patches = patch_embed(cnn_features)  # Shape: (batch, num_patches, embed_dim)
    
    # ===== TRANSFORMER ENCODER BLOCKS =====
    # Stack multiple transformer blocks for deep spatial understanding
    x = encoded_patches
    for i in range(num_transformer_blocks):
        transformer_block = TransformerBlock(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout_rate=dropout_rate,
            name=f'transformer_block_{i+1}'
        )
        x = transformer_block(x)
    
    # ===== ATTENTION POOLING =====
    # Learn to focus on the most important diseased regions
    attention_weights = layers.Dense(1, activation='softmax', name='attention_weights')(x)
    attention_weights = layers.Reshape((-1,), name='attention_reshape')(attention_weights)
    attention_weights = layers.Softmax(name='attention_softmax')(attention_weights)
    attention_weights = layers.Reshape((-1, 1), name='attention_expand')(attention_weights)
    
    # Apply attention weights
    attended_features = layers.Multiply(name='attention_multiply')([x, attention_weights])
    
    # Global representation
    global_representation = layers.GlobalAveragePooling1D(name='global_pool')(attended_features)
    
    # ===== CLASSIFICATION HEAD =====
    # Final layers for disease classification with advanced regularization
    
    # First dense layer with batch normalization
    x = layers.Dense(512, name='fc1')(global_representation)
    x = layers.BatchNormalization(name='bn_fc1')(x)
    x = layers.Activation('relu', name='relu_fc1')(x)
    x = layers.Dropout(dropout_rate * 5, name='dropout_fc1')(x)  # Higher dropout for dense layer
    
    # Second dense layer
    x = layers.Dense(256, name='fc2')(x)
    x = layers.BatchNormalization(name='bn_fc2')(x)
    x = layers.Activation('relu', name='relu_fc2')(x)
    x = layers.Dropout(dropout_rate * 3, name='dropout_fc2')(x)
    
    # Output layer with softmax activation for probability distribution
    outputs = layers.Dense(num_classes, activation='softmax', name='disease_prediction')(x)
    
    # Create model
    model = keras.Model(inputs, outputs, name='hybrid_disease_classifier')
    
    print(f"✅ Hybrid Model Created:")
    print(f"   Total Parameters: {model.count_params():,}")
    print(f"   Input Shape: {model.input_shape}")
    print(f"   Output Shape: {model.output_shape}")
    
    return model


def create_baseline_cnn_model(input_shape: Tuple[int, int, int] = (224, 224, 3),
                             num_classes: int = 10) -> keras.Model:
    """
    Create baseline CNN-only model for comparison.
    
    This simpler model serves as a baseline to demonstrate the
    performance improvements achieved by the hybrid architecture.
    It uses only convolutional layers without transformer components.
    
    Args:
        input_shape: Input image dimensions
        num_classes: Number of disease classes
        
    Returns:
        Baseline CNN model
    """
    
    inputs = layers.Input(shape=input_shape, name='leaf_image')
    
    # CNN backbone (similar to feature extractor but with classification head)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Classification head
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='disease_prediction')(x)
    
    model = keras.Model(inputs, outputs, name='baseline_cnn_classifier')
    return model


def compile_model(model: keras.Model, 
                  learning_rate: float = 0.001,
                  optimizer: str = 'adamw') -> keras.Model:
    """
    Compile model with optimized settings for plant disease classification.
    
    Uses advanced optimizer settings and metrics specifically chosen
    for multi-class disease classification tasks.
    
    Args:
        model: Keras model to compile
        learning_rate: Initial learning rate
        optimizer: Optimizer type ('adamw', 'adam', 'rmsprop')
        
    Returns:
        Compiled model ready for training
    """
    
    # Choose optimizer
    if optimizer.lower() == 'adamw':
        opt = keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=0.0001,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
    elif optimizer.lower() == 'adam':
        opt = keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
    else:  # rmsprop
        opt = keras.optimizers.RMSprop(
            learning_rate=learning_rate,
            rho=0.9,
            momentum=0.0,
            epsilon=1e-07
        )
    
    # Compile with appropriate loss and metrics
    model.compile(
        optimizer=opt,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            'top_k_categorical_accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall')
        ]
    )
    
    return model


if __name__ == "__main__":
    # Example usage and testing
    print("🌱 Hybrid Deep Learning Model Architecture")
    print("=" * 60)
    
    # Create models
    print("Creating Hybrid CNN + Transformer + Attention Model...")
    hybrid_model = create_hybrid_model(
        input_shape=(224, 224, 3),
        num_classes=10,
        embed_dim=256,
        num_heads=8,
        ff_dim=512
    )
    
    print("\nCreating Baseline CNN Model...")
    baseline_model = create_baseline_cnn_model(
        input_shape=(224, 224, 3),
        num_classes=10
    )
    
    # Compile models
    hybrid_model = compile_model(hybrid_model, learning_rate=0.001)
    baseline_model = compile_model(baseline_model, learning_rate=0.001)
    
    # Print summaries
    print("\n" + "="*60)
    print("HYBRID MODEL ARCHITECTURE")
    print("="*60)
    hybrid_model.summary()
    
    print(f"\nModel Comparison:")
    print(f"Hybrid Model Parameters: {hybrid_model.count_params():,}")
    print(f"Baseline Model Parameters: {baseline_model.count_params():,}")
    print(f"Parameter Increase: {((hybrid_model.count_params() / baseline_model.count_params()) - 1) * 100:.1f}%")
    
    print("\n✅ Model architecture ready for training!")
    print("📊 Use ml_models/train.py to train the model")
    print("🔮 Use ml_models/predictor.py for predictions")