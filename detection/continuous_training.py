"""
Complete Training System with Continuous Learning and Accuracy Monitoring

This system implements:
1. Full training with PlantVillage dataset
2. Continuous learning from user uploads
3. Real-time accuracy monitoring and evaluation
4. Model performance tracking and reporting
5. Automatic model updates based on performance improvements
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, List, Optional
import shutil
from collections import defaultdict

# Lazy loading for TensorFlow
tf = None

def _lazy_import_tensorflow():
    """Lazy import TensorFlow to avoid startup delays"""
    global tf
    if tf is None:
        try:
            import tensorflow as tf_module
            tf = tf_module
            logger.info("TensorFlow loaded for continuous training")
        except ImportError as e:
            logger.warning(f"TensorFlow not available: {e}")
            tf = None
    return tf

from .model_hybrid import create_hybrid_model, compile_model
from .data_preprocessing import create_data_generators, PlantVillageDataManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContinuousTrainingSystem:
    """
    Advanced training system with continuous learning capabilities.
    
    Features:
    - Complete initial training on organized PlantVillage dataset
    - Continuous learning from user uploads
    - Real-time accuracy monitoring
    - Performance tracking and model versioning
    - Automatic model updates based on accuracy improvements
    """
    
    def __init__(self, base_dir: str = "."):
        self.base_dir = Path(base_dir)
        self.models_dir = self.base_dir / "trained_models"
        self.logs_dir = self.base_dir / "training_logs"
        self.user_data_dir = self.base_dir / "datasets" / "user_uploaded"
        self.combined_data_dir = self.base_dir / "datasets" / "combined_training"
        
        # Create directories
        for dir_path in [self.models_dir, self.logs_dir, self.user_data_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Training configuration
        self.training_config = {
            'initial_epochs': 50,
            'continuous_epochs': 5,
            'batch_size': 16,
            'learning_rate': 0.001,
            'continuous_learning_rate': 0.0001,
            'patience': 10,
            'min_accuracy_improvement': 0.005,  # 0.5% minimum improvement
            'evaluation_frequency': 10  # Evaluate every 10 user uploads
        }
        
        # Performance tracking
        self.performance_history = []
        self.current_model_accuracy = 0.0
        self.user_uploads_count = 0
        
        # Initialize data manager
        self.data_manager = PlantVillageDataManager(
            base_data_dir=str(self.base_dir / "datasets")
        )
    
    def complete_initial_training(self) -> Dict:
        """
        Perform complete initial training with the full PlantVillage dataset.
        
        This creates a robust baseline model with high accuracy on the 
        organized PlantVillage dataset before any user interactions.
        """
        
        logger.info("🚀 Starting Complete Initial Training...")
        
        # Lazy load TensorFlow
        tf_module = _lazy_import_tensorflow()
        if tf_module is None:
            raise ImportError("TensorFlow is required for training")
        
        # Ensure dataset is properly organized
        if not (self.combined_data_dir / "dataset_stats.json").exists():
            logger.info("📁 Organizing PlantVillage dataset...")
            self.data_manager.combine_datasets()
        
        # Create hybrid model
        logger.info("🏗️ Creating hybrid model...")
        model = create_hybrid_model(
            input_shape=(224, 224, 3),
            num_classes=4,
            embed_dim=256,
            num_heads=8,
            ff_dim=512
        )
        
        model = compile_model(model, learning_rate=self.training_config['learning_rate'])
        
        logger.info(f"📊 Model created with {model.count_params():,} parameters")
        
        # Create data generators
        logger.info("📁 Creating data generators...")
        train_gen, val_gen, test_gen = create_data_generators(
            data_dir=str(self.combined_data_dir),
            batch_size=self.training_config['batch_size'],
            target_size=(224, 224)
        )
        
        logger.info(f"📈 Dataset Information:")
        logger.info(f"   Training samples: {train_gen.samples}")
        logger.info(f"   Validation samples: {val_gen.samples}")
        logger.info(f"   Test samples: {test_gen.samples}")
        logger.info(f"   Classes: {list(train_gen.class_indices.keys())}")
        
        # Create training callbacks
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_save_path = self.models_dir / f"complete_hybrid_{timestamp}"
        model_save_path.mkdir(exist_ok=True)
        
        callbacks = [
            tf_module.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=self.training_config['patience'],
                restore_best_weights=True,
                verbose=1
            ),
            tf_module.keras.callbacks.ModelCheckpoint(
                filepath=str(model_save_path / "best_model.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            tf_module.keras.callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            tf_module.keras.callbacks.CSVLogger(
                filename=str(self.logs_dir / f"complete_training_{timestamp}.csv")
            ),
            tf_module.keras.callbacks.TensorBoard(
                log_dir=str(self.logs_dir / f"tensorboard_{timestamp}")
            )
        ]
        
        # Train the model
        logger.info("🎯 Starting complete training...")
        try:
            history = model.fit(
                train_gen,
                epochs=self.training_config['initial_epochs'],
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluate on test set
            logger.info("🧪 Evaluating on test set...")
            test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
            
            # Calculate detailed metrics
            predictions = model.predict(test_gen, verbose=1)
            y_true = test_gen.classes
            y_pred = np.argmax(predictions, axis=1)
            
            # Calculate per-class accuracy
            from sklearn.metrics import classification_report, confusion_matrix
            
            class_names = list(train_gen.class_indices.keys())
            classification_rep = classification_report(
                y_true, y_pred, target_names=class_names, output_dict=True
            )
            
            confusion_mat = confusion_matrix(y_true, y_pred)
            
            # Store results
            training_results = {
                'timestamp': timestamp,
                'model_type': 'complete_hybrid',
                'training_accuracy': float(history.history['accuracy'][-1]),
                'validation_accuracy': float(history.history['val_accuracy'][-1]),
                'test_accuracy': float(test_accuracy),
                'best_validation_accuracy': float(max(history.history['val_accuracy'])),
                'epochs_trained': len(history.history['accuracy']),
                'total_parameters': model.count_params(),
                'training_samples': train_gen.samples,
                'validation_samples': val_gen.samples,
                'test_samples': test_gen.samples,
                'class_report': classification_rep,
                'confusion_matrix': confusion_mat.tolist(),
                'class_names': class_names
            }
            
            # Save the best model to detection directory
            best_model_path = model_save_path / "best_model.h5"
            if best_model_path.exists():
                detection_model_path = self.base_dir / "detection" / "best_hybrid.h5"
                shutil.copy2(best_model_path, detection_model_path)
                logger.info(f"✅ Model deployed to: {detection_model_path}")
            
            # Update current model accuracy
            self.current_model_accuracy = training_results['test_accuracy']
            
            # Save training results
            results_path = self.logs_dir / f"complete_training_results_{timestamp}.json"
            with open(results_path, 'w') as f:
                json.dump(training_results, f, indent=2)
            
            # Update model info
            model_info = {
                "model_type": "complete_hybrid_trained",
                "timestamp": timestamp,
                "parameters": int(model.count_params()),
                "test_accuracy": float(test_accuracy),
                "best_validation_accuracy": float(max(history.history['val_accuracy'])),
                "epochs_trained": len(history.history['accuracy']),
                "classes": class_names,
                "training_samples": train_gen.samples,
                "description": "Complete hybrid CNN + Transformer + Attention model trained on full PlantVillage dataset"
            }
            
            with open(self.base_dir / "detection" / "model_info.json", 'w') as f:
                json.dump(model_info, f, indent=2)
            
            logger.info("🎉 Complete initial training finished!")
            logger.info(f"📊 Final Results:")
            logger.info(f"   Training Accuracy: {training_results['training_accuracy']:.4f}")
            logger.info(f"   Validation Accuracy: {training_results['validation_accuracy']:.4f}")
            logger.info(f"   Test Accuracy: {training_results['test_accuracy']:.4f}")
            logger.info(f"   Best Validation Accuracy: {training_results['best_validation_accuracy']:.4f}")
            
            # Print per-class accuracy
            logger.info("📈 Per-Class Accuracy:")
            for class_name in class_names:
                class_acc = classification_rep[class_name]['precision']
                logger.info(f"   {class_name}: {class_acc:.4f}")
            
            return training_results
            
        except Exception as e:
            logger.error(f"❌ Training failed: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def add_user_image_for_training(self, image_path: str, disease_class: str, 
                                  user_id: str = "anonymous") -> Dict:
        """
        Add a user-uploaded image to the continuous learning pipeline.
        
        This method:
        1. Adds the labeled image to the training dataset
        2. Increments the user upload counter
        3. Triggers retraining if threshold is reached
        4. Monitors and reports accuracy improvements
        """
        
        logger.info(f"📸 Adding user image for continuous learning...")
        
        try:
            # Add image to user dataset
            result = self.data_manager.add_user_image(
                image_path=image_path,
                disease_class=disease_class
            )
            
            if result['status'] != 'success':
                return result
            
            # Increment upload counter
            self.user_uploads_count += 1
            
            # Log the addition
            upload_log = {
                'timestamp': datetime.now().isoformat(),
                'user_id': user_id,
                'disease_class': disease_class,
                'image_path': result['saved_path'],
                'upload_count': self.user_uploads_count
            }
            
            # Save upload log
            log_path = self.logs_dir / "user_uploads.json"
            if log_path.exists():
                with open(log_path, 'r') as f:
                    logs = json.load(f)
            else:
                logs = []
            
            logs.append(upload_log)
            with open(log_path, 'w') as f:
                json.dump(logs, f, indent=2)
            
            logger.info(f"✅ User image added. Total uploads: {self.user_uploads_count}")
            
            # Check if we should trigger continuous training
            should_retrain = (
                self.user_uploads_count % self.training_config['evaluation_frequency'] == 0
            )
            
            response = {
                'status': 'success',
                'upload_count': self.user_uploads_count,
                'should_retrain': should_retrain,
                'saved_path': result['saved_path']
            }
            
            if should_retrain:
                logger.info("🔄 Triggering continuous learning...")
                training_result = self.continuous_learning_update()
                response['training_result'] = training_result
            
            return response
            
        except Exception as e:
            logger.error(f"❌ Error adding user image: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def continuous_learning_update(self) -> Dict:
        """
        Perform continuous learning update with new user data.
        
        This method:
        1. Combines existing data with new user uploads
        2. Fine-tunes the current model with new data
        3. Evaluates performance improvements
        4. Updates the deployed model if accuracy improves
        """
        
        logger.info("🔄 Starting continuous learning update...")
        
        try:
            # Recombine datasets with new user data
            logger.info("📁 Recombining datasets with new user data...")
            combine_result = self.data_manager.combine_datasets()
            
            if combine_result['status'] != 'success':
                return combine_result
            
            # Load current model
            current_model_path = self.base_dir / "detection" / "best_hybrid.h5"
            if not current_model_path.exists():
                logger.error("❌ No current model found for continuous learning")
                return {'status': 'error', 'message': 'No base model found'}
            
            logger.info("📂 Loading current model for fine-tuning...")
            model = tf.keras.models.load_model(str(current_model_path))
            
            # Reduce learning rate for fine-tuning
            model.optimizer.learning_rate = self.training_config['continuous_learning_rate']
            
            # Create data generators
            train_gen, val_gen, test_gen = create_data_generators(
                data_dir=str(self.combined_data_dir),
                batch_size=self.training_config['batch_size'],
                target_size=(224, 224)
            )
            
            logger.info(f"📈 Updated dataset: {train_gen.samples} training samples")
            
            # Fine-tune the model
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_accuracy',
                    patience=3,
                    restore_best_weights=True,
                    verbose=1
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_accuracy',
                    factor=0.5,
                    patience=2,
                    min_lr=1e-8,
                    verbose=1
                )
            ]
            
            logger.info("🎯 Fine-tuning model with new data...")
            history = model.fit(
                train_gen,
                epochs=self.training_config['continuous_epochs'],
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluate updated model
            logger.info("🧪 Evaluating updated model...")
            test_loss, new_test_accuracy = model.evaluate(test_gen, verbose=1)
            
            # Check if accuracy improved
            accuracy_improvement = new_test_accuracy - self.current_model_accuracy
            
            logger.info(f"📊 Accuracy Comparison:")
            logger.info(f"   Previous: {self.current_model_accuracy:.4f}")
            logger.info(f"   New: {new_test_accuracy:.4f}")
            logger.info(f"   Improvement: {accuracy_improvement:.4f}")
            
            should_update_model = accuracy_improvement >= self.training_config['min_accuracy_improvement']
            
            continuous_result = {
                'timestamp': timestamp,
                'previous_accuracy': float(self.current_model_accuracy),
                'new_accuracy': float(new_test_accuracy),
                'accuracy_improvement': float(accuracy_improvement),
                'model_updated': should_update_model,
                'training_samples': train_gen.samples,
                'user_uploads_processed': self.user_uploads_count
            }
            
            if should_update_model:
                # Save and deploy updated model
                updated_model_path = self.models_dir / f"continuous_update_{timestamp}.h5"
                model.save(str(updated_model_path))
                
                # Update deployed model
                shutil.copy2(updated_model_path, current_model_path)
                
                # Update current accuracy
                self.current_model_accuracy = new_test_accuracy
                
                logger.info("✅ Model updated and deployed!")
                
                # Update model info
                with open(self.base_dir / "detection" / "model_info.json", 'r') as f:
                    model_info = json.load(f)
                
                model_info.update({
                    "last_update": timestamp,
                    "test_accuracy": float(new_test_accuracy),
                    "continuous_updates": model_info.get("continuous_updates", 0) + 1,
                    "total_training_samples": train_gen.samples
                })
                
                with open(self.base_dir / "detection" / "model_info.json", 'w') as f:
                    json.dump(model_info, f, indent=2)
                
            else:
                logger.info("ℹ️ Model accuracy did not improve enough. Keeping current model.")
            
            # Save continuous learning log
            self.performance_history.append(continuous_result)
            
            performance_log_path = self.logs_dir / "continuous_learning_log.json"
            with open(performance_log_path, 'w') as f:
                json.dump(self.performance_history, f, indent=2)
            
            return continuous_result
            
        except Exception as e:
            logger.error(f"❌ Continuous learning failed: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def get_current_model_accuracy(self) -> Dict:
        """Get current model performance metrics."""
        
        try:
            # Load model info
            model_info_path = self.base_dir / "detection" / "model_info.json"
            if model_info_path.exists():
                with open(model_info_path, 'r') as f:
                    model_info = json.load(f)
            else:
                return {'status': 'error', 'message': 'No model info found'}
            
            # Get performance history
            performance_log_path = self.logs_dir / "continuous_learning_log.json"
            if performance_log_path.exists():
                with open(performance_log_path, 'r') as f:
                    performance_history = json.load(f)
            else:
                performance_history = []
            
            # Calculate statistics
            total_updates = len(performance_history)
            if total_updates > 0:
                avg_improvement = np.mean([p['accuracy_improvement'] for p in performance_history])
                total_improvement = performance_history[-1]['new_accuracy'] - performance_history[0]['previous_accuracy']
            else:
                avg_improvement = 0.0
                total_improvement = 0.0
            
            return {
                'status': 'success',
                'current_accuracy': self.current_model_accuracy,
                'model_info': model_info,
                'total_continuous_updates': total_updates,
                'average_improvement_per_update': float(avg_improvement),
                'total_accuracy_improvement': float(total_improvement),
                'user_uploads_count': self.user_uploads_count,
                'performance_history': performance_history[-5:] if performance_history else []  # Last 5 updates
            }
            
        except Exception as e:
            logger.error(f"❌ Error getting model accuracy: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def force_model_evaluation(self) -> Dict:
        """Force a complete model evaluation on test set."""
        
        logger.info("🧪 Performing forced model evaluation...")
        
        try:
            # Load current model
            current_model_path = self.base_dir / "detection" / "best_hybrid.h5"
            if not current_model_path.exists():
                return {'status': 'error', 'message': 'No model found'}
            
            model = tf.keras.models.load_model(str(current_model_path))
            
            # Create test data generator
            _, _, test_gen = create_data_generators(
                data_dir=str(self.combined_data_dir),
                batch_size=self.training_config['batch_size'],
                target_size=(224, 224)
            )
            
            # Evaluate model
            test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
            
            # Get detailed predictions
            predictions = model.predict(test_gen, verbose=1)
            y_true = test_gen.classes
            y_pred = np.argmax(predictions, axis=1)
            
            # Calculate metrics
            from sklearn.metrics import classification_report, accuracy_score
            
            class_names = list(test_gen.class_indices.keys())
            overall_accuracy = accuracy_score(y_true, y_pred)
            classification_rep = classification_report(
                y_true, y_pred, target_names=class_names, output_dict=True
            )
            
            evaluation_result = {
                'timestamp': datetime.now().isoformat(),
                'test_accuracy': float(test_accuracy),
                'overall_accuracy': float(overall_accuracy),
                'test_samples': test_gen.samples,
                'class_report': classification_rep,
                'class_names': class_names
            }
            
            # Update current accuracy
            self.current_model_accuracy = test_accuracy
            
            logger.info(f"📊 Model Evaluation Results:")
            logger.info(f"   Test Accuracy: {test_accuracy:.4f}")
            logger.info(f"   Overall Accuracy: {overall_accuracy:.4f}")
            
            return evaluation_result
            
        except Exception as e:
            logger.error(f"❌ Model evaluation failed: {str(e)}")
            return {'status': 'error', 'message': str(e)}


def run_complete_training_pipeline():
    """Run the complete training pipeline."""
    
    print("🚀 Starting Complete Training Pipeline with Continuous Learning")
    print("=" * 70)
    
    # Initialize training system
    training_system = ContinuousTrainingSystem()
    
    # Run complete initial training
    print("🎯 Phase 1: Complete Initial Training")
    initial_results = training_system.complete_initial_training()
    
    if initial_results.get('status') == 'error':
        print(f"❌ Initial training failed: {initial_results['message']}")
        return initial_results
    
    print("✅ Initial training completed successfully!")
    print(f"🎉 Final Test Accuracy: {initial_results['test_accuracy']:.4f}")
    
    # Get current model status
    print("\n📊 Phase 2: Model Performance Monitoring")
    accuracy_info = training_system.get_current_model_accuracy()
    
    if accuracy_info['status'] == 'success':
        print("📈 Current Model Status:")
        print(f"   Accuracy: {accuracy_info['current_accuracy']:.4f}")
        print(f"   User Uploads: {accuracy_info['user_uploads_count']}")
        print(f"   Continuous Updates: {accuracy_info['total_continuous_updates']}")
    
    print("\n🔄 Continuous Learning System Ready!")
    print("📸 Users can now upload images for continuous model improvement")
    
    return {
        'initial_training': initial_results,
        'current_status': accuracy_info,
        'system_ready': True
    }


if __name__ == "__main__":
    results = run_complete_training_pipeline()
    print("\n" + "=" * 70)
    print("🎊 Training Pipeline Completed!")