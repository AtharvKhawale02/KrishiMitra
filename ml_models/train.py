"""
Comprehensive Training Script for Hybrid Deep Learning Model

This script trains a state-of-the-art Hybrid CNN + Transformer + Attention model
for plant leaf disease detection using the PlantVillage dataset.

Features:
- Automatic dataset loading and preprocessing
- Advanced data augmentation techniques
- Learning rate scheduling and early stopping
- Model checkpointing and performance monitoring
- Comprehensive evaluation and visualization
- TensorBoard integration for training monitoring

Usage:
    python ml_models/train.py --epochs 100 --batch_size 32 --learning_rate 0.001
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import datetime
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from sklearn.classification_report import classification_report
from sklearn.confusion_matrix import confusion_matrix

# Local imports
from detection.model_hybrid import create_hybrid_model, create_baseline_cnn_model, compile_model
from detection.data_preprocessing import LeafImagePreprocessor

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configure GPU memory growth
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU acceleration enabled: {len(gpus)} GPU(s) found")
    except RuntimeError as e:
        print(f"⚠️ GPU configuration error: {e}")
else:
    print("💻 Using CPU for training")

# PlantVillage disease classes (comprehensive 10-class classification)
DISEASE_CLASSES = [
    'Bacterial_spot',
    'Early_blight', 
    'Healthy',
    'Late_blight',
    'Leaf_Mold',
    'Mosaic_virus',
    'Septoria_leaf_spot',
    'Spider_mites',
    'Target_Spot',
    'Yellow_Curl_Virus'
]

print(f"🎯 Training for {len(DISEASE_CLASSES)} disease classes:")
for i, disease in enumerate(DISEASE_CLASSES):
    print(f"  {i}: {disease}")


class HybridModelTrainer:
    """
    Comprehensive trainer for Hybrid CNN + Transformer + Attention model.
    
    This trainer handles:
    - Dataset loading and preprocessing
    - Model architecture creation and compilation
    - Training with advanced callbacks
    - Performance evaluation and visualization
    - Model saving and deployment preparation
    """
    
    def __init__(self, data_dir: str, model_save_dir: str = "trained_models", 
                 input_shape: tuple = (224, 224, 3), num_classes: int = 10):
        self.data_dir = Path(data_dir)
        self.model_save_dir = Path(model_save_dir)
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Create timestamp for this training run
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_name = f"hybrid_model_{self.timestamp}"
        self.experiment_dir = self.model_save_dir / self.experiment_name
        
        # Create directories
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        (self.experiment_dir / "checkpoints").mkdir(exist_ok=True)
        (self.experiment_dir / "logs").mkdir(exist_ok=True)
        (self.experiment_dir / "plots").mkdir(exist_ok=True)
        
        print(f"🚀 Initializing training experiment: {self.experiment_name}")
        print(f"📁 Experiment directory: {self.experiment_dir}")
        
        # Initialize components
        self.model = None
        self.train_generator = None
        self.val_generator = None
        self.test_generator = None
        self.history = None
        
    def prepare_data(self, batch_size: int = 32, validation_split: float = 0.2):
        """
        Prepare data generators with advanced augmentation.
        
        Creates optimized data pipelines with:
        - Real-time data augmentation for training
        - Proper normalization and preprocessing
        - Efficient batch loading
        - Memory optimization
        """
        
        print("📊 Preparing data generators...")
        
        # Initialize preprocessor
        preprocessor = LeafImagePreprocessor(target_size=self.input_shape[:2])
        
        # Enhanced data augmentation for leaf disease detection
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=25,           # Account for different leaf orientations
            width_shift_range=0.15,      # Handle varying leaf positions
            height_shift_range=0.15,
            shear_range=0.15,            # Natural leaf shape variations
            zoom_range=0.25,             # Different camera distances
            horizontal_flip=True,        # Leaves can be photographed from either side
            vertical_flip=False,         # Leaves don't naturally grow upside down
            brightness_range=[0.7, 1.3], # Various lighting conditions
            channel_shift_range=20,      # Color variations due to lighting
            fill_mode='nearest',
            validation_split=validation_split
        )
        
        # No augmentation for validation and test data
        val_test_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split
        )
        
        # Create generators
        self.train_generator = train_datagen.flow_from_directory(
            self.data_dir / 'train',
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=True,
            subset='training',
            seed=42
        )
        
        self.val_generator = train_datagen.flow_from_directory(
            self.data_dir / 'train',  # Use training data with validation split
            target_size=self.input_shape[:2],
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False,
            subset='validation',
            seed=42
        )
        
        # Test generator (separate test directory)
        test_dir = self.data_dir / 'test'
        if test_dir.exists():
            self.test_generator = val_test_datagen.flow_from_directory(
                test_dir,
                target_size=self.input_shape[:2],
                batch_size=batch_size,
                class_mode='categorical',
                shuffle=False
            )
        else:
            print("⚠️ No separate test directory found. Using validation data for testing.")
            self.test_generator = self.val_generator
        
        # Log dataset information
        print(f"✅ Data generators created:")
        print(f"  📚 Training samples: {self.train_generator.samples}")
        print(f"  🔍 Validation samples: {self.val_generator.samples}")
        print(f"  🧪 Test samples: {self.test_generator.samples}")
        print(f"  📦 Batch size: {batch_size}")
        print(f"  🎯 Classes found: {list(self.train_generator.class_indices.keys())}")
    
    def create_model(self, model_type: str = "hybrid", learning_rate: float = 0.001):
        """
        Create and compile the model.
        
        Args:
            model_type: "hybrid" for CNN+Transformer+Attention, "baseline" for CNN-only
            learning_rate: Initial learning rate
        """
        
        print(f"🏗️ Creating {model_type} model...")
        
        if model_type == "hybrid":
            self.model = create_hybrid_model(
                input_shape=self.input_shape,
                num_classes=self.num_classes,
                embed_dim=256,
                num_heads=8,
                ff_dim=512
            )
            print("✅ Hybrid CNN + Transformer + Attention model created")
        else:
            self.model = create_baseline_cnn_model(
                input_shape=self.input_shape,
                num_classes=self.num_classes
            )
            print("✅ Baseline CNN model created")
        
        # Compile model with custom optimizer settings
        optimizer = keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=0.0001,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            amsgrad=False
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        # Print model summary
        print(f"📈 Model parameters: {self.model.count_params():,}")
        
        # Save model architecture
        model_summary_path = self.experiment_dir / "model_architecture.txt"
        with open(model_summary_path, 'w') as f:
            self.model.summary(print_fn=lambda x: f.write(x + '\n'))
        
        return self.model
    
    def create_callbacks(self, monitor: str = 'val_accuracy', patience: int = 15):
        """
        Create advanced training callbacks.
        
        Callbacks include:
        - Model checkpointing (save best model)
        - Early stopping (prevent overfitting)
        - Learning rate reduction (adaptive learning)
        - TensorBoard logging (training visualization)
        - CSV logging (training history)
        """
        
        callbacks = []
        
        # Model checkpoint - save best model
        checkpoint_path = self.experiment_dir / "checkpoints" / "best_model.h5"
        checkpoint = ModelCheckpoint(
            str(checkpoint_path),
            monitor=monitor,
            verbose=1,
            save_best_only=True,
            save_weights_only=False,
            mode='max' if 'accuracy' in monitor else 'min'
        )
        callbacks.append(checkpoint)
        
        # Early stopping - prevent overfitting
        early_stopping = EarlyStopping(
            monitor=monitor,
            patience=patience,
            verbose=1,
            mode='max' if 'accuracy' in monitor else 'min',
            restore_best_weights=True
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction - adaptive learning
        reduce_lr = ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=1,
            mode='max' if 'accuracy' in monitor else 'min'
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard logging
        tensorboard_dir = self.experiment_dir / "logs" / "tensorboard"
        tensorboard = TensorBoard(
            log_dir=str(tensorboard_dir),
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard)
        
        # CSV logging
        csv_logger = keras.callbacks.CSVLogger(
            str(self.experiment_dir / "training_history.csv"),
            append=False
        )
        callbacks.append(csv_logger)
        
        print(f"🔧 Created {len(callbacks)} training callbacks")
        return callbacks
    
    def train_model(self, epochs: int = 100, batch_size: int = 32, 
                   validation_split: float = 0.2, learning_rate: float = 0.001,
                   model_type: str = "hybrid"):
        """
        Complete training pipeline.
        
        This method orchestrates the entire training process:
        1. Data preparation and augmentation
        2. Model creation and compilation
        3. Callback setup
        4. Training execution
        5. Performance evaluation
        """
        
        print(f"🎯 Starting training with the following parameters:")
        print(f"  📊 Dataset: {self.data_dir}")
        print(f"  🏗️ Model type: {model_type}")
        print(f"  🔄 Epochs: {epochs}")
        print(f"  📦 Batch size: {batch_size}")
        print(f"  📈 Learning rate: {learning_rate}")
        print(f"  🔍 Validation split: {validation_split}")
        
        # Step 1: Prepare data
        self.prepare_data(batch_size=batch_size, validation_split=validation_split)
        
        # Step 2: Create model
        self.create_model(model_type=model_type, learning_rate=learning_rate)
        
        # Step 3: Setup callbacks
        callbacks = self.create_callbacks()
        
        # Step 4: Train model
        print("🚀 Starting training...")
        start_time = datetime.datetime.now()
        
        self.history = self.model.fit(
            self.train_generator,
            steps_per_epoch=self.train_generator.samples // batch_size,
            epochs=epochs,
            validation_data=self.val_generator,
            validation_steps=self.val_generator.samples // batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        end_time = datetime.datetime.now()
        training_duration = end_time - start_time
        print(f"✅ Training completed in {training_duration}")
        
        # Step 5: Save final model
        final_model_path = self.experiment_dir / "final_model.h5"
        self.model.save(str(final_model_path))
        print(f"💾 Final model saved: {final_model_path}")
        
        # Step 6: Evaluate model
        self.evaluate_model()
        
        # Step 7: Create visualizations
        self.create_visualizations()
        
        return self.history
    
    def evaluate_model(self):
        """
        Comprehensive model evaluation.
        
        Performs detailed evaluation including:
        - Test accuracy and loss
        - Per-class performance metrics
        - Confusion matrix analysis
        - Classification report
        """
        
        print("📊 Evaluating model performance...")
        
        # Test set evaluation
        test_loss, test_accuracy, test_top_k = self.model.evaluate(
            self.test_generator,
            verbose=1
        )
        
        print(f"🎯 Test Results:")
        print(f"  📉 Test Loss: {test_loss:.4f}")
        print(f"  🎯 Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print(f"  🏆 Top-K Accuracy: {test_top_k:.4f} ({test_top_k*100:.2f}%)")
        
        # Generate predictions for detailed analysis
        print("🔍 Generating predictions for detailed analysis...")
        predictions = self.model.predict(self.test_generator, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = self.test_generator.classes
        
        # Classification report
        class_names = list(self.test_generator.class_indices.keys())
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=class_names,
            output_dict=True
        )
        
        # Save detailed results
        results = {
            'experiment_name': self.experiment_name,
            'timestamp': self.timestamp,
            'model_type': 'hybrid',
            'test_metrics': {
                'loss': float(test_loss),
                'accuracy': float(test_accuracy),
                'top_k_accuracy': float(test_top_k)
            },
            'classification_report': report,
            'class_names': class_names,
            'training_params': {
                'input_shape': self.input_shape,
                'num_classes': self.num_classes,
                'total_params': int(self.model.count_params())
            }
        }
        
        results_path = self.experiment_dir / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📋 Detailed results saved: {results_path}")
        
        # Print per-class metrics
        print("\n📊 Per-Class Performance:")
        for class_name in class_names:
            metrics = report[class_name]
            print(f"  {class_name:20} | Precision: {metrics['precision']:.3f} | "
                  f"Recall: {metrics['recall']:.3f} | F1: {metrics['f1-score']:.3f}")
        
        return results
    
    def create_visualizations(self):
        """
        Create comprehensive training and evaluation visualizations.
        
        Generates:
        - Training history plots (accuracy, loss)
        - Confusion matrix heatmap
        - Per-class performance charts
        - Model architecture diagram
        """
        
        print("📈 Creating visualizations...")
        
        # Set style for better plots
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Training History Plots
        if self.history is not None:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Training History - {self.experiment_name}', fontsize=16)
            
            # Accuracy plots
            axes[0, 0].plot(self.history.history['accuracy'], label='Training', linewidth=2)
            axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation', linewidth=2)
            axes[0, 0].set_title('Model Accuracy')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Loss plots
            axes[0, 1].plot(self.history.history['loss'], label='Training', linewidth=2)
            axes[0, 1].plot(self.history.history['val_loss'], label='Validation', linewidth=2)
            axes[0, 1].set_title('Model Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # Top-K Accuracy
            if 'top_k_categorical_accuracy' in self.history.history:
                axes[1, 0].plot(self.history.history['top_k_categorical_accuracy'], 
                               label='Training Top-K', linewidth=2)
                axes[1, 0].plot(self.history.history['val_top_k_categorical_accuracy'], 
                               label='Validation Top-K', linewidth=2)
                axes[1, 0].set_title('Top-K Accuracy')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Top-K Accuracy')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)
            
            # Learning Rate (if available)
            if 'lr' in self.history.history:
                axes[1, 1].plot(self.history.history['lr'], linewidth=2, color='red')
                axes[1, 1].set_title('Learning Rate Schedule')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].set_yscale('log')
                axes[1, 1].grid(True, alpha=0.3)
            else:
                axes[1, 1].text(0.5, 0.5, 'Learning Rate\nData Not Available', 
                               ha='center', va='center', transform=axes[1, 1].transAxes)
            
            plt.tight_layout()
            history_plot_path = self.experiment_dir / "plots" / "training_history.png"
            plt.savefig(history_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"📊 Training history plot saved: {history_plot_path}")
        
        # 2. Confusion Matrix
        try:
            predictions = self.model.predict(self.test_generator, verbose=0)
            predicted_classes = np.argmax(predictions, axis=1)
            true_classes = self.test_generator.classes
            class_names = list(self.test_generator.class_indices.keys())
            
            cm = confusion_matrix(true_classes, predicted_classes)
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_names, yticklabels=class_names)
            plt.title(f'Confusion Matrix - {self.experiment_name}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            
            confusion_plot_path = self.experiment_dir / "plots" / "confusion_matrix.png"
            plt.savefig(confusion_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"🔥 Confusion matrix saved: {confusion_plot_path}")
            
        except Exception as e:
            print(f"⚠️ Could not generate confusion matrix: {e}")
        
        print("✅ All visualizations created successfully!")


def main():
    """Main training function with command line arguments."""
    
    parser = argparse.ArgumentParser(description='Train Hybrid Deep Learning Model for Plant Disease Detection')
    parser.add_argument('--data_dir', type=str, default='datasets/plantvillage_organized',
                       help='Path to organized dataset directory')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--model_type', type=str, choices=['hybrid', 'baseline'], default='hybrid',
                       help='Model architecture type')
    parser.add_argument('--validation_split', type=float, default=0.2,
                       help='Validation split ratio')
    
    args = parser.parse_args()
    
    print("🌱 Krishi Mitra - Hybrid Deep Learning Model Training")
    print("=" * 60)
    print(f"📊 Dataset: {args.data_dir}")
    print(f"🏗️ Model: {args.model_type}")
    print(f"🔄 Epochs: {args.epochs}")
    print(f"📦 Batch Size: {args.batch_size}")
    print(f"📈 Learning Rate: {args.learning_rate}")
    print("=" * 60)
    
    # Verify dataset exists
    data_path = Path(args.data_dir)
    if not data_path.exists():
        print(f"❌ Dataset directory not found: {args.data_dir}")
        print("Please ensure the PlantVillage dataset is organized in the specified directory.")
        return
    
    # Check for required subdirectories
    required_dirs = ['train', 'validation', 'test']
    missing_dirs = [d for d in required_dirs if not (data_path / d).exists()]
    if missing_dirs:
        print(f"⚠️ Missing required directories: {missing_dirs}")
        print("Dataset should contain 'train', 'validation', and 'test' directories.")
        
        # Try to use only train directory if others are missing
        if (data_path / 'train').exists():
            print("📂 Found 'train' directory. Will use validation split from training data.")
        else:
            print("❌ No training data found. Cannot proceed.")
            return
    
    # Initialize trainer
    trainer = HybridModelTrainer(args.data_dir)
    
    try:
        # Train model
        history = trainer.train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=args.validation_split,
            learning_rate=args.learning_rate,
            model_type=args.model_type
        )
        
        print("🎉 Training completed successfully!")
        print(f"📁 Results saved in: {trainer.experiment_dir}")
        print(f"💾 Best model: {trainer.experiment_dir}/checkpoints/best_model.h5")
        print(f"📊 Training logs: {trainer.experiment_dir}/training_history.csv")
        print(f"📈 Visualizations: {trainer.experiment_dir}/plots/")
        
    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()