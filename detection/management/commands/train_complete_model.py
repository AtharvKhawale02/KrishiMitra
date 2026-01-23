"""
Django management command to run complete model training.

Usage:
    python manage.py train_complete_model
    
This command will:
1. Run complete initial training with PlantVillage dataset
2. Evaluate model performance
3. Deploy the trained model
4. Report training results
"""

from django.core.management.base import BaseCommand
from django.conf import settings
import os
import sys

# Add the detection module to the path
detection_path = os.path.join(settings.BASE_DIR, 'detection')
sys.path.append(detection_path)

from detection.continuous_training import ContinuousTrainingSystem


class Command(BaseCommand):
    help = 'Run complete model training with PlantVillage dataset'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--epochs',
            type=int,
            default=50,
            help='Number of epochs for training (default: 50)'
        )
        
        parser.add_argument(
            '--batch-size',
            type=int,
            default=16,
            help='Batch size for training (default: 16)'
        )
        
        parser.add_argument(
            '--learning-rate',
            type=float,
            default=0.001,
            help='Learning rate for training (default: 0.001)'
        )
    
    def handle(self, *args, **options):
        """Execute the complete training pipeline."""
        
        self.stdout.write(
            self.style.SUCCESS('🚀 Starting Complete Model Training Pipeline')
        )
        
        try:
            # Initialize training system
            training_system = ContinuousTrainingSystem()
            
            # Update training configuration with command line arguments
            training_system.training_config.update({
                'initial_epochs': options['epochs'],
                'batch_size': options['batch_size'],
                'learning_rate': options['learning_rate']
            })
            
            self.stdout.write(f"📋 Training Configuration:")
            self.stdout.write(f"   Epochs: {options['epochs']}")
            self.stdout.write(f"   Batch Size: {options['batch_size']}")
            self.stdout.write(f"   Learning Rate: {options['learning_rate']}")
            
            # Run complete training
            self.stdout.write(
                self.style.WARNING('🎯 Starting complete initial training...')
            )
            
            results = training_system.complete_initial_training()
            
            if results.get('status') == 'error':
                self.stdout.write(
                    self.style.ERROR(f"❌ Training failed: {results['message']}")
                )
                return
            
            # Report results
            self.stdout.write(
                self.style.SUCCESS('✅ Training completed successfully!')
            )
            
            self.stdout.write(f"📊 Training Results:")
            self.stdout.write(f"   Training Accuracy: {results['training_accuracy']:.4f}")
            self.stdout.write(f"   Validation Accuracy: {results['validation_accuracy']:.4f}")
            self.stdout.write(f"   Test Accuracy: {results['test_accuracy']:.4f}")
            self.stdout.write(f"   Best Validation Accuracy: {results['best_validation_accuracy']:.4f}")
            self.stdout.write(f"   Epochs Trained: {results['epochs_trained']}")
            self.stdout.write(f"   Total Parameters: {results['total_parameters']:,}")
            
            # Per-class accuracy
            if 'class_report' in results:
                self.stdout.write(f"\n📈 Per-Class Performance:")
                for class_name in results['class_names']:
                    precision = results['class_report'][class_name]['precision']
                    recall = results['class_report'][class_name]['recall']
                    f1_score = results['class_report'][class_name]['f1-score']
                    
                    self.stdout.write(
                        f"   {class_name:15}: "
                        f"Precision={precision:.3f}, "
                        f"Recall={recall:.3f}, "
                        f"F1={f1_score:.3f}"
                    )
            
            # Dataset info
            self.stdout.write(f"\n📁 Dataset Information:")
            self.stdout.write(f"   Training Samples: {results['training_samples']:,}")
            self.stdout.write(f"   Validation Samples: {results['validation_samples']:,}")
            self.stdout.write(f"   Test Samples: {results['test_samples']:,}")
            
            self.stdout.write(
                self.style.SUCCESS(
                    '\n🎉 Complete training pipeline finished successfully!'
                )
            )
            
            self.stdout.write(
                '🔄 The trained model has been deployed and is ready for use.'
            )
            
            self.stdout.write(
                '📸 Users can now upload images for continuous model improvement.'
            )
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f"❌ Training pipeline failed: {str(e)}")
            )
            raise