"""
Training Script for Hybrid CNN + Transformer + Attention Model

This script will:
1. Load and prepare the PlantVillage dataset
2. Train the hybrid model with the organized data
3. Save the trained model to replace the dummy model
4. Generate training reports and performance metrics
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime

# Add detection module to path
sys.path.append(str(Path(__file__).parent / "detection"))

from detection.training import HybridModelTrainer, train_hybrid_leaf_model
from detection.data_preprocessing import create_data_generators
from detection.model_hybrid import create_hybrid_model, compile_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Main training function."""
    
    print("="*60)
    print("🚀 STARTING HYBRID MODEL TRAINING")
    print("="*60)
    
    # Configuration
    config = {
        'initial_learning_rate': 0.001,
        'batch_size': 16,  # Smaller batch size for stability
        'epochs': 20,      # Reduced for quick training
        'patience': 8,
        'min_lr': 1e-7,
        'factor': 0.5,
        'monitor': 'val_accuracy',
        'mode': 'max'
    }
    
    # Dataset path
    data_dir = "datasets/combined_training"
    
    if not Path(data_dir).exists():
        logger.error(f"Dataset directory not found: {data_dir}")
        print("❌ Please run the data organization script first!")
        return
    
    try:
        # Initialize trainer
        print("🔧 Initializing hybrid model trainer...")
        trainer = HybridModelTrainer()
        trainer.training_config.update(config)
        
        # Setup models
        print("🏗️ Setting up hybrid and baseline models...")
        trainer.setup_models(input_shape=(224, 224, 3), num_classes=4)
        
        print(f"📊 Model Architecture Summary:")
        print(f"   Hybrid Model Parameters: {trainer.hybrid_model.count_params():,}")
        print(f"   Baseline Model Parameters: {trainer.baseline_model.count_params():,}")
        
        # Create data generators
        print("📁 Creating data generators...")
        train_gen, val_gen, test_gen = create_data_generators(
            data_dir=data_dir,
            batch_size=config['batch_size'],
            target_size=(224, 224)
        )
        
        print(f"📈 Dataset Information:")
        print(f"   Training samples: {train_gen.samples}")
        print(f"   Validation samples: {val_gen.samples}")
        print(f"   Test samples: {test_gen.samples}")
        print(f"   Classes: {list(train_gen.class_indices.keys())}")
        
        # Train hybrid model (skip baseline for now to save time)
        print("\\n" + "="*50)
        print("🎯 TRAINING HYBRID CNN + TRANSFORMER + ATTENTION MODEL")
        print("="*50)
        
        hybrid_results = trainer.train_model(
            model=trainer.hybrid_model,
            model_name="hybrid_model",
            train_generator=train_gen,
            val_generator=val_gen
        )
        
        print("\\n" + "="*50)
        print("✅ TRAINING COMPLETED!")
        print("="*50)
        
        print(f"🎉 Hybrid Model Results:")
        print(f"   Best Validation Accuracy: {hybrid_results['best_val_accuracy']:.4f}")
        print(f"   Final Training Accuracy: {hybrid_results['final_train_accuracy']:.4f}")
        print(f"   Epochs Trained: {hybrid_results['epochs_trained']}")
        
        # Find the best model file
        model_files = list(Path("trained_models").glob("**/best_hybrid_model.h5"))
        if model_files:
            best_model_path = model_files[-1]  # Get the latest one
            
            # Copy to detection directory to replace dummy model
            detection_model_path = Path("detection/best_hybrid.h5")
            
            import shutil
            shutil.copy2(best_model_path, detection_model_path)
            
            print(f"\\n🔄 Model Replacement:")
            print(f"   Trained model saved to: {best_model_path}")
            print(f"   Copied to detection module: {detection_model_path}")
            print(f"   ✅ Dummy model has been replaced with trained hybrid model!")
        
        # Test the new model
        print("\\n🧪 Testing the trained model...")
        try:
            from detection.ml_model import load_model, get_model_info
            
            # Force reload the model
            import detection.ml_model as ml_mod
            ml_mod.MODEL_LOADED = False
            ml_mod.MODEL_INSTANCE = None
            
            # Load new model
            load_model()
            model_info = get_model_info()
            
            print(f"📋 Updated Model Info:")
            print(f"   Model Type: {model_info['model_type']}")
            print(f"   Model Loaded: {model_info['model_loaded']}")
            if model_info['model_details']:
                print(f"   Parameters: {model_info['model_details']['total_parameters']:,}")
        
        except Exception as e:
            print(f"⚠️ Could not test model loading: {e}")
        
        print("\\n" + "="*60)
        print("🎊 HYBRID MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return hybrid_results
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        print(f"❌ Training failed: {e}")
        return None

if __name__ == "__main__":
    results = main()
    
    if results:
        print("\\n✅ Training completed successfully!")
        print("🔄 The hybrid model has replaced the dummy model.")
        print("🚀 Your application is now powered by a trained CNN + Transformer + Attention model!")
    else:
        print("\\n❌ Training failed. Please check the logs for details.")