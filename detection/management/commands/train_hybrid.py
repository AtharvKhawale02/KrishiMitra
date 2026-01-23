"""
Django Management Command: Train Hybrid Model

This command provides a comprehensive interface for training the hybrid 
CNN + Transformer + Attention model with PlantVillage dataset integration.

Usage:
    python manage.py train_hybrid --epochs 100 --compare-models --save-best
    python manage.py train_hybrid --incremental --dataset-size 5000
    python manage.py train_hybrid --evaluate-only --model-path best_hybrid.h5

Features:
- Hybrid vs baseline model comparison
- Incremental training with user data
- Advanced callbacks and monitoring
- Automatic model saving and evaluation
- Training curve visualization
"""

import os
import logging
from pathlib import Path
from django.core.management.base import BaseCommand, CommandError
from django.conf import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Train the hybrid CNN + Transformer + Attention model for leaf disease detection'
    
    def add_arguments(self, parser):
        """Add command-line arguments for flexible training configuration."""
        
        # Training parameters
        parser.add_argument(
            '--epochs',
            type=int,
            default=50,
            help='Number of training epochs (default: 50)'
        )
        
        parser.add_argument(
            '--batch-size',
            type=int,
            default=32,
            help='Training batch size (default: 32)'
        )
        
        parser.add_argument(
            '--learning-rate',
            type=float,
            default=0.001,
            help='Learning rate for RMSprop optimizer (default: 0.001)'
        )
        
        # Training modes
        parser.add_argument(
            '--compare-models',
            action='store_true',
            help='Train both hybrid and baseline models for comparison'
        )
        
        parser.add_argument(
            '--incremental',
            action='store_true',
            help='Perform incremental training with user-uploaded data'
        )
        
        parser.add_argument(
            '--evaluate-only',
            action='store_true',
            help='Only evaluate existing model without training'
        )
        
        # Data options
        parser.add_argument(
            '--dataset-size',
            type=int,
            default=None,
            help='Limit dataset size for faster training (useful for testing)'
        )
        
        parser.add_argument(
            '--validation-split',
            type=float,
            default=0.2,
            help='Validation data split ratio (default: 0.2)'
        )
        
        # Output options
        parser.add_argument(
            '--save-best',
            action='store_true',
            help='Save the best model during training'
        )
        
        parser.add_argument(
            '--output-dir',
            type=str,
            default='detection',
            help='Directory to save trained models (default: detection)'
        )
        
        parser.add_argument(
            '--model-path',
            type=str,
            default=None,
            help='Path to existing model for evaluation or incremental training'
        )
        
        # Advanced options
        parser.add_argument(
            '--no-visualization',
            action='store_true',
            help='Skip training curve visualization'
        )
        
        parser.add_argument(
            '--verbose',
            action='store_true',
            help='Enable verbose logging and training output'
        )

    def handle(self, *args, **options):
        """Main command execution logic."""
        
        self.stdout.write(
            self.style.SUCCESS('🚀 Starting Hybrid Model Training System')
        )
        
        # Validate dependencies
        if not self._check_dependencies():
            raise CommandError("Required dependencies not available")
        
        # Import training components
        try:
            from detection.training import HybridModelTrainer
            from detection.data_preprocessing import PlantVillageDataManager
            from detection.evaluation import ModelEvaluator
            
        except ImportError as e:
            raise CommandError(f"Failed to import training components: {str(e)}")
        
        # Initialize components
        trainer = HybridModelTrainer()
        data_manager = PlantVillageDataManager()
        evaluator = ModelEvaluator()
        
        # Configure verbosity
        if options['verbose']:
            logging.getLogger().setLevel(logging.DEBUG)
            trainer.verbose = 2
        else:
            trainer.verbose = 1
        
        try:
            if options['evaluate_only']:
                self._evaluate_model(evaluator, options)
            elif options['incremental']:
                self._incremental_training(trainer, data_manager, evaluator, options)
            elif options['compare_models']:
                self._compare_models(trainer, data_manager, evaluator, options)
            else:
                self._train_hybrid_model(trainer, data_manager, evaluator, options)
                
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'❌ Training failed: {str(e)}')
            )
            raise CommandError(str(e))
        
        self.stdout.write(
            self.style.SUCCESS('✅ Training completed successfully!')
        )

    def _check_dependencies(self):
        """Check if all required dependencies are available."""
        
        required_modules = [
            'tensorflow',
            'cv2',
            'matplotlib',
            'sklearn'
        ]
        
        missing_modules = []
        for module in required_modules:
            try:
                __import__(module)
            except ImportError:
                missing_modules.append(module)
        
        if missing_modules:
            self.stdout.write(
                self.style.ERROR(
                    f"❌ Missing required modules: {', '.join(missing_modules)}"
                )
            )
            self.stdout.write(
                "Please install missing dependencies:"
            )
            self.stdout.write(
                "pip install tensorflow opencv-python matplotlib scikit-learn"
            )
            return False
        
        self.stdout.write(
            self.style.SUCCESS("✅ All dependencies available")
        )
        return True

    def _prepare_data(self, data_manager, options):
        """Prepare training data with PlantVillage integration."""
        
        self.stdout.write("📊 Preparing training data...")
        
        # Setup PlantVillage dataset
        self.stdout.write("🌱 Setting up PlantVillage dataset...")
        data_manager.setup_plantvillage_dataset()
        
        # Check if PlantVillage data exists
        if not any(data_manager.plantvillage_dir.iterdir()):
            self.stdout.write(
                self.style.WARNING(
                    "⚠️ PlantVillage dataset not found. Using available data only."
                )
            )
        
        # Prepare combined dataset
        dataset_info = data_manager.combine_datasets(
            train_split=0.7,
            val_split=options['validation_split']
        )
        
        # Create data generators from organized PlantVillage dataset
        from detection.data_preprocessing import create_data_generators
        organized_dataset_dir = "datasets/plantvillage_organized"
        
        # Check if organized dataset exists
        if not Path(organized_dataset_dir).exists():
            self.stdout.write(
                self.style.ERROR("❌ Organized dataset not found. Please organize PlantVillage data first.")
            )
            return
            
        train_data, val_data, test_data = create_data_generators(
            organized_dataset_dir,
            batch_size=options['batch_size'],
            target_size=(224, 224)
        )
        
        self.stdout.write(
            self.style.SUCCESS(
                f"✅ Data prepared: {train_data.samples} train, {val_data.samples} validation, {test_data.samples} test"
            )
        )
        
        return train_data, val_data

    def _train_hybrid_model(self, trainer, data_manager, evaluator, options):
        """Train the hybrid model only."""
        
        self.stdout.write("🎯 Training Hybrid CNN + Transformer + Attention Model")
        
        # Prepare data
        train_data, val_data = self._prepare_data(data_manager, options)
        
        # Configure training parameters
        training_config = {
            'epochs': options['epochs'],
            'batch_size': options['batch_size'],
            'learning_rate': options['learning_rate'],
            'save_best': options['save_best'],
            'output_dir': options['output_dir']
        }
        
        # Build hybrid model
        from detection.model_hybrid import create_hybrid_model, compile_model
        hybrid_model = create_hybrid_model(
            input_shape=(224, 224, 3),
            num_classes=train_data.num_classes
        )
        
        # Compile with RMSprop optimizer
        hybrid_model = compile_model(hybrid_model, learning_rate=options['learning_rate'])
        
        # Configure trainer
        trainer.epochs = options['epochs']
        
        # Train hybrid model
        history = trainer.train_model(
            hybrid_model, 
            "hybrid_model",
            train_data, 
            val_data
        )
        
        # Evaluate and visualize
        self._post_training_evaluation(evaluator, hybrid_model, val_data, history, options)

    def _compare_models(self, trainer, data_manager, evaluator, options):
        """Train and compare hybrid vs baseline models."""
        
        self.stdout.write("⚖️ Training and Comparing Hybrid vs Baseline Models")
        
        # Prepare data
        train_data, val_data = self._prepare_data(data_manager, options)
        
        # Configure training parameters
        training_config = {
            'epochs': options['epochs'],
            'batch_size': options['batch_size'],
            'learning_rate': options['learning_rate'],
            'save_best': options['save_best'],
            'output_dir': options['output_dir']
        }
        
        # Train both models
        results = trainer.train_hybrid_vs_baseline(
            train_data, val_data, **training_config
        )
        
        # Detailed comparison evaluation
        evaluator.compare_models(
            results['hybrid']['model'],
            results['baseline']['model'],
            val_data,
            save_plots=not options['no_visualization']
        )
        
        # Display results summary
        self._display_comparison_results(results)

    def _incremental_training(self, trainer, data_manager, evaluator, options):
        """Perform incremental training with user data."""
        
        self.stdout.write("📈 Incremental Training with User Data")
        
        # Check for existing model
        model_path = options.get('model_path')
        if not model_path:
            model_files = ['best_hybrid.h5', 'best_baseline.h5', 'model.h5']
            for file in model_files:
                if Path(options['output_dir']) / file.exists():
                    model_path = str(Path(options['output_dir']) / file)
                    break
        
        if not model_path or not Path(model_path).exists():
            raise CommandError("No existing model found for incremental training")
        
        self.stdout.write(f"Loading existing model: {model_path}")
        
        # Prepare user data
        user_data = data_manager.get_user_data_generator()
        if user_data.samples == 0:
            self.stdout.write(
                self.style.WARNING("⚠️ No user data available for incremental training")
            )
            return
        
        # Perform incremental training
        updated_model = trainer.incremental_training(
            model_path,
            user_data,
            epochs=min(options['epochs'], 20),  # Limit epochs for incremental
            learning_rate=options['learning_rate'] * 0.1  # Lower learning rate
        )
        
        # Evaluate updated model
        self._post_training_evaluation(evaluator, updated_model, user_data, None, options)

    def _evaluate_model(self, evaluator, options):
        """Evaluate existing model without training."""
        
        self.stdout.write("📊 Evaluating Existing Model")
        
        model_path = options.get('model_path')
        if not model_path:
            # Try to find best available model
            model_files = ['best_hybrid.h5', 'best_baseline.h5', 'model.h5']
            for file in model_files:
                file_path = Path(options['output_dir']) / file
                if file_path.exists():
                    model_path = str(file_path)
                    break
        
        if not model_path or not Path(model_path).exists():
            raise CommandError("No model found for evaluation")
        
        self.stdout.write(f"Evaluating model: {model_path}")
        
        # Load and evaluate model
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            
            # Get test data if available
            from detection.data_preprocessing import PlantVillageDataManager
            data_manager = PlantVillageDataManager()
            _, test_data = data_manager.prepare_combined_dataset()
            
            # Perform evaluation
            metrics = evaluator.evaluate_model(model, test_data)
            self._display_evaluation_results(metrics)
            
        except Exception as e:
            raise CommandError(f"Evaluation failed: {str(e)}")

    def _post_training_evaluation(self, evaluator, model, test_data, history, options):
        """Perform post-training evaluation and visualization."""
        
        if not options['no_visualization'] and history:
            self.stdout.write("📈 Generating training visualizations...")
            evaluator.plot_training_history(history)
        
        if test_data:
            self.stdout.write("🔍 Evaluating model performance...")
            metrics = evaluator.evaluate_model(model, test_data)
            self._display_evaluation_results(metrics)

    def _display_comparison_results(self, results):
        """Display model comparison results."""
        
        self.stdout.write("\n" + "="*60)
        self.stdout.write(self.style.SUCCESS("MODEL COMPARISON RESULTS"))
        self.stdout.write("="*60)
        
        for model_type, data in results.items():
            self.stdout.write(f"\n{model_type.upper()} MODEL:")
            self.stdout.write(f"  Final Accuracy: {data['final_accuracy']:.4f}")
            self.stdout.write(f"  Best Accuracy: {data['best_accuracy']:.4f}")
            self.stdout.write(f"  Training Time: {data['training_time']:.2f} seconds")
        
        # Determine winner
        hybrid_acc = results['hybrid']['best_accuracy']
        baseline_acc = results['baseline']['best_accuracy']
        
        if hybrid_acc > baseline_acc:
            improvement = ((hybrid_acc - baseline_acc) / baseline_acc) * 100
            self.stdout.write(
                self.style.SUCCESS(
                    f"\n🏆 HYBRID MODEL WINS! ({improvement:.2f}% improvement)"
                )
            )
        else:
            self.stdout.write(
                self.style.WARNING(
                    "\n⚠️ Baseline model performed better. Consider hyperparameter tuning."
                )
            )

    def _display_evaluation_results(self, metrics):
        """Display evaluation metrics."""
        
        self.stdout.write("\n" + "="*50)
        self.stdout.write(self.style.SUCCESS("EVALUATION RESULTS"))
        self.stdout.write("="*50)
        
        for metric, value in metrics.items():
            if isinstance(value, float):
                self.stdout.write(f"{metric}: {value:.4f}")
            else:
                self.stdout.write(f"{metric}: {value}")
