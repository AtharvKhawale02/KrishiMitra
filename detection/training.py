"""
Advanced Training Pipeline for Hybrid CNN + Transformer + Attention Model

This module implements a comprehensive training system that includes:
1. RMSprop optimizer with learning rate scheduling
2. Early stopping and model checkpointing
3. Integration of PlantVillage + user-uploaded data
4. Advanced training strategies for hybrid architectures
5. Model comparison (hybrid vs CNN baseline)

The training pipeline is designed to handle the complexity of hybrid models
while ensuring optimal performance and preventing overfitting.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, 
    CSVLogger, TensorBoard
)
import numpy as np
import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional

from .model_hybrid import create_hybrid_model, create_baseline_cnn_model, compile_model
from .data_preprocessing import PlantVillageDataManager, create_data_generators

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridModelTrainer:
    """
    Advanced trainer for hybrid CNN + Transformer + Attention model.
    
    This trainer implements state-of-the-art training strategies:
    - RMSprop optimization for stable convergence
    - Learning rate scheduling for optimal performance
    - Early stopping to prevent overfitting
    - Model checkpointing for best model preservation
    - Comprehensive logging and monitoring
    """
    
    def __init__(self, model_save_dir: str = "trained_models", 
                 logs_dir: str = "training_logs"):
        self.model_save_dir = Path(model_save_dir)
        self.logs_dir = Path(logs_dir)
        
        # Create directories
        self.model_save_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        
        # Training configuration
        self.training_config = {
            'initial_learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'patience': 15,
            'min_lr': 1e-7,
            'factor': 0.5,
            'monitor': 'val_accuracy',
            'mode': 'max'
        }
        
        # Model architectures
        self.hybrid_model = None
        self.baseline_model = None
        
        # Training history
        self.training_history = {}
        
    def setup_models(self, input_shape: Tuple = (224, 224, 3), num_classes: int = 4):
        """
        Initialize both hybrid and baseline models for comparison.
        
        The hybrid model combines CNN, Transformer, and Attention mechanisms
        while the baseline uses CNN only. This allows direct performance comparison.
        """
        
        logger.info("Setting up models...")
        
        # Create hybrid model (CNN + Transformer + Attention)
        self.hybrid_model = create_hybrid_model(
            input_shape=input_shape,
            num_classes=num_classes,
            embed_dim=256,
            num_heads=8,
            ff_dim=512
        )
        
        # Create baseline CNN model for comparison
        self.baseline_model = create_baseline_cnn_model(
            input_shape=input_shape,
            num_classes=num_classes
        )
        
        # Compile both models with RMSprop optimizer
        self.hybrid_model = compile_model(
            self.hybrid_model, 
            learning_rate=self.training_config['initial_learning_rate']
        )
        
        self.baseline_model = compile_model(
            self.baseline_model,
            learning_rate=self.training_config['initial_learning_rate']
        )
        
        logger.info(f"Hybrid model parameters: {self.hybrid_model.count_params():,}")
        logger.info(f"Baseline model parameters: {self.baseline_model.count_params():,}")
        
    def create_callbacks(self, model_name: str) -> list:
        """
        Create comprehensive callbacks for training monitoring and control.
        
        Callbacks include:
        - EarlyStopping: Prevents overfitting by stopping when validation metrics plateau
        - ModelCheckpoint: Saves best model based on validation accuracy
        - ReduceLROnPlateau: Adaptive learning rate for better convergence
        - CSVLogger: Detailed training metrics logging
        - TensorBoard: Visual training monitoring
        """
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = self.model_save_dir / f"{model_name}_{timestamp}"
        model_dir.mkdir(exist_ok=True)
        
        callbacks = [
            # Early stopping to prevent overfitting
            EarlyStopping(
                monitor=self.training_config['monitor'],
                patience=self.training_config['patience'],
                restore_best_weights=True,
                verbose=1,
                mode=self.training_config['mode']
            ),
            
            # Save best model checkpoint
            ModelCheckpoint(
                filepath=str(model_dir / f"best_{model_name}.h5"),
                monitor=self.training_config['monitor'],
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
                mode=self.training_config['mode']
            ),
            
            # Adaptive learning rate reduction
            ReduceLROnPlateau(
                monitor=self.training_config['monitor'],
                factor=self.training_config['factor'],
                patience=self.training_config['patience'] // 2,
                min_lr=self.training_config['min_lr'],
                verbose=1,
                mode=self.training_config['mode']
            ),
            
            # CSV logging for detailed metrics
            CSVLogger(
                filename=str(self.logs_dir / f"{model_name}_{timestamp}_training.csv"),
                append=False
            ),
            
            # TensorBoard for visual monitoring
            TensorBoard(
                log_dir=str(self.logs_dir / f"{model_name}_{timestamp}_tensorboard"),
                histogram_freq=1,
                write_graph=True,
                write_images=True
            )
        ]
        
        return callbacks
    
    def train_model(self, model: keras.Model, model_name: str,
                   train_generator, val_generator) -> Dict:
        """
        Train a model with comprehensive monitoring and optimization.
        
        This method implements advanced training strategies:
        1. RMSprop optimization for stable convergence on complex architectures
        2. Learning rate scheduling for optimal performance
        3. Early stopping based on validation accuracy
        4. Comprehensive logging and checkpointing
        
        Args:
            model: Keras model to train
            model_name: Name for saving and logging
            train_generator: Training data generator
            val_generator: Validation data generator
            
        Returns:
            Dictionary containing training history and metrics
        """
        
        logger.info(f"Starting training for {model_name}...")
        
        # Create callbacks
        callbacks = self.create_callbacks(model_name)
        
        # Calculate steps per epoch
        steps_per_epoch = len(train_generator)
        validation_steps = len(val_generator)
        
        try:
            # Train the model
            history = model.fit(
                train_generator,
                epochs=self.training_config['epochs'],
                steps_per_epoch=steps_per_epoch,
                validation_data=val_generator,
                validation_steps=validation_steps,
                callbacks=callbacks,
                verbose=1
            )
            
            # Store training history
            self.training_history[model_name] = {
                'history': history.history,
                'final_train_accuracy': history.history['accuracy'][-1],
                'final_val_accuracy': history.history['val_accuracy'][-1],
                'best_val_accuracy': max(history.history['val_accuracy']),
                'epochs_trained': len(history.history['accuracy']),
                'total_params': model.count_params()
            }
            
            logger.info(f"Training completed for {model_name}")
            logger.info(f"Best validation accuracy: {self.training_history[model_name]['best_val_accuracy']:.4f}")
            
            return self.training_history[model_name]
            
        except Exception as e:
            logger.error(f"Error during training {model_name}: {str(e)}")
            raise
    
    def train_hybrid_vs_baseline(self, data_dir: str) -> Dict:
        """
        Train both hybrid and baseline models for performance comparison.
        
        This method trains both architectures on the same dataset to demonstrate
        the performance improvements achieved by the hybrid approach:
        
        Hybrid Model Benefits:
        - CNN layers extract local disease patterns (lesions, spots, discoloration)
        - Transformer captures global spatial relationships across the leaf
        - Attention mechanism highlights the most relevant diseased regions
        - Combined approach provides superior accuracy and interpretability
        
        Args:
            data_dir: Path to combined dataset (PlantVillage + user data)
            
        Returns:
            Comprehensive comparison results
        """
        
        logger.info("Starting hybrid vs baseline comparison training...")
        
        # Create data generators
        train_gen, val_gen, test_gen = create_data_generators(
            data_dir=data_dir,
            batch_size=self.training_config['batch_size'],
            target_size=(224, 224)
        )
        
        logger.info(f"Training samples: {train_gen.samples}")
        logger.info(f"Validation samples: {val_gen.samples}")
        logger.info(f"Test samples: {test_gen.samples}")
        
        # Train baseline CNN model
        logger.info("=" * 50)
        logger.info("TRAINING BASELINE CNN MODEL")
        logger.info("=" * 50)
        
        baseline_results = self.train_model(
            model=self.baseline_model,
            model_name="baseline_cnn",
            train_generator=train_gen,
            val_generator=val_gen
        )
        
        # Train hybrid model
        logger.info("=" * 50)
        logger.info("TRAINING HYBRID CNN+TRANSFORMER+ATTENTION MODEL")
        logger.info("=" * 50)
        
        hybrid_results = self.train_model(
            model=self.hybrid_model,
            model_name="hybrid_model",
            train_generator=train_gen,
            val_generator=val_gen
        )
        
        # Compare results
        comparison_results = {
            'baseline_cnn': baseline_results,
            'hybrid_model': hybrid_results,
            'comparison': {
                'accuracy_improvement': hybrid_results['best_val_accuracy'] - baseline_results['best_val_accuracy'],
                'parameter_ratio': hybrid_results['total_params'] / baseline_results['total_params'],
                'training_efficiency': {
                    'baseline_epochs': baseline_results['epochs_trained'],
                    'hybrid_epochs': hybrid_results['epochs_trained']
                }
            },
            'dataset_info': {
                'training_samples': train_gen.samples,
                'validation_samples': val_gen.samples,
                'test_samples': test_gen.samples,
                'class_indices': train_gen.class_indices
            }
        }
        
        # Save comparison results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = self.logs_dir / f"model_comparison_{timestamp}.json"
        
        with open(results_path, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                return obj
            
            # Deep convert the results
            json_safe_results = json.loads(
                json.dumps(comparison_results, default=convert_numpy)
            )
            json.dump(json_safe_results, f, indent=2)
        
        # Log comparison summary
        logger.info("=" * 50)
        logger.info("TRAINING COMPARISON SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Baseline CNN Accuracy: {baseline_results['best_val_accuracy']:.4f}")
        logger.info(f"Hybrid Model Accuracy: {hybrid_results['best_val_accuracy']:.4f}")
        logger.info(f"Accuracy Improvement: {comparison_results['comparison']['accuracy_improvement']:.4f}")
        logger.info(f"Parameter Increase: {comparison_results['comparison']['parameter_ratio']:.2f}x")
        
        return comparison_results
    
    def incremental_training(self, base_model_path: str, new_data_dir: str,
                           epochs: int = 10, learning_rate: float = 0.0001) -> Dict:
        """
        Perform incremental training with new user-uploaded data.
        
        This method enables continuous learning by:
        1. Loading a pre-trained model
        2. Fine-tuning on new user data
        3. Preserving knowledge from original training
        4. Adapting to new image domains and conditions
        
        Incremental training benefits:
        - Adapts model to user-specific image conditions
        - Improves performance on real-world deployment scenarios
        - Enables continuous improvement without full retraining
        """
        
        logger.info("Starting incremental training with new user data...")
        
        try:
            # Load pre-trained model
            model = keras.models.load_model(base_model_path)
            logger.info(f"Loaded pre-trained model from {base_model_path}")
            
            # Reduce learning rate for fine-tuning
            model.optimizer.learning_rate = learning_rate
            
            # Create data generators for new data
            train_gen, val_gen, _ = create_data_generators(
                data_dir=new_data_dir,
                batch_size=16,  # Smaller batch size for fine-tuning
                target_size=(224, 224)
            )
            
            # Create fine-tuning callbacks
            callbacks = [
                EarlyStopping(
                    monitor='val_accuracy',
                    patience=5,
                    restore_best_weights=True,
                    verbose=1
                ),
                ModelCheckpoint(
                    filepath=base_model_path.replace('.h5', '_finetuned.h5'),
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                )
            ]
            
            # Fine-tune the model
            history = model.fit(
                train_gen,
                epochs=epochs,
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            results = {
                'status': 'success',
                'epochs_trained': len(history.history['accuracy']),
                'final_accuracy': history.history['val_accuracy'][-1],
                'improvement': history.history['val_accuracy'][-1] - history.history['val_accuracy'][0]
            }
            
            logger.info(f"Incremental training completed. Final accuracy: {results['final_accuracy']:.4f}")
            return results
            
        except Exception as e:
            logger.error(f"Error during incremental training: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def get_training_summary(self) -> Dict:
        """Get comprehensive summary of all training experiments."""
        
        return {
            'models_trained': list(self.training_history.keys()),
            'training_config': self.training_config,
            'training_history': self.training_history,
            'best_model': max(
                self.training_history.items(),
                key=lambda x: x[1]['best_val_accuracy']
            )[0] if self.training_history else None
        }


def train_hybrid_leaf_model(data_dir: str, config: Optional[Dict] = None) -> Dict:
    """
    Main training function for hybrid leaf disease detection model.
    
    This function orchestrates the complete training pipeline:
    1. Dataset preparation and validation
    2. Model architecture setup
    3. Training with advanced optimization
    4. Performance comparison and evaluation
    5. Model saving and deployment preparation
    
    Args:
        data_dir: Path to combined training dataset
        config: Optional training configuration overrides
        
    Returns:
        Comprehensive training results and model paths
    """
    
    logger.info("Starting hybrid leaf disease detection model training...")
    
    # Initialize trainer
    trainer = HybridModelTrainer()
    
    # Override config if provided
    if config:
        trainer.training_config.update(config)
    
    # Setup models
    trainer.setup_models()
    
    # Execute training comparison
    results = trainer.train_hybrid_vs_baseline(data_dir)
    
    # Save training summary
    summary = trainer.get_training_summary()
    summary_path = trainer.logs_dir / f"training_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    logger.info(f"Training completed! Results saved to {trainer.logs_dir}")
    
    return results


if __name__ == "__main__":
    # Example usage
    print("Hybrid Model Training Pipeline")
    print("=" * 50)
    
    # This would be called with actual dataset path
    # results = train_hybrid_leaf_model("datasets/combined_training")
    
    print("Training pipeline setup completed!")
    print("To start training, call: train_hybrid_leaf_model('path/to/dataset')")
