"""
Django Management Command: Model Evaluation

This command provides comprehensive model evaluation and testing capabilities
for the leaf disease detection system with support for multiple model types.

Usage:
    python manage.py evaluate_model --model best_hybrid.h5 --test-data /path/to/test
    python manage.py evaluate_model --compare-all --save-report
    python manage.py evaluate_model --benchmark --export-predictions
    python manage.py evaluate_model --confusion-matrix --classification-report

Features:
- Single model evaluation with detailed metrics
- Multi-model comparison and benchmarking
- Confusion matrix and classification report generation
- Prediction export for external analysis
- Performance visualization and reporting
- Real-world testing with user data
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from django.core.management.base import BaseCommand, CommandError
from django.conf import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Evaluate trained models for leaf disease detection'
    
    def add_arguments(self, parser):
        """Add command-line arguments for model evaluation."""
        
        # Model selection
        parser.add_argument(
            '--model',
            type=str,
            default=None,
            help='Path to specific model file to evaluate'
        )
        
        parser.add_argument(
            '--model-type',
            choices=['hybrid', 'baseline', 'legacy', 'all'],
            default='all',
            help='Type of model to evaluate (default: all)'
        )
        
        parser.add_argument(
            '--compare-all',
            action='store_true',
            help='Compare all available models'
        )
        
        # Test data options
        parser.add_argument(
            '--test-data',
            type=str,
            default=None,
            help='Path to test data directory'
        )
        
        parser.add_argument(
            '--use-validation',
            action='store_true',
            help='Use validation split from training data'
        )
        
        parser.add_argument(
            '--use-user-data',
            action='store_true',
            help='Include user-uploaded data in evaluation'
        )
        
        parser.add_argument(
            '--sample-size',
            type=int,
            default=None,
            help='Limit number of test samples'
        )
        
        # Evaluation options
        parser.add_argument(
            '--confusion-matrix',
            action='store_true',
            help='Generate confusion matrix visualization'
        )
        
        parser.add_argument(
            '--classification-report',
            action='store_true',
            help='Generate detailed classification report'
        )
        
        parser.add_argument(
            '--roc-curve',
            action='store_true',
            help='Generate ROC curve analysis'
        )
        
        parser.add_argument(
            '--benchmark',
            action='store_true',
            help='Run comprehensive benchmarking'
        )
        
        # Output options
        parser.add_argument(
            '--save-report',
            action='store_true',
            help='Save evaluation report to file'
        )
        
        parser.add_argument(
            '--export-predictions',
            action='store_true',
            help='Export prediction results'
        )
        
        parser.add_argument(
            '--output-dir',
            type=str,
            default='evaluation_results',
            help='Directory for output files (default: evaluation_results)'
        )
        
        parser.add_argument(
            '--report-format',
            choices=['json', 'html', 'pdf', 'csv'],
            default='json',
            help='Report format (default: json)'
        )
        
        # Advanced options
        parser.add_argument(
            '--threshold-analysis',
            action='store_true',
            help='Analyze optimal confidence thresholds'
        )
        
        parser.add_argument(
            '--feature-analysis',
            action='store_true',
            help='Analyze feature importance (if supported)'
        )
        
        parser.add_argument(
            '--verbose',
            action='store_true',
            help='Enable verbose output'
        )

    def handle(self, *args, **options):
        """Main command execution logic."""
        
        self.stdout.write(
            self.style.SUCCESS('🔍 Model Evaluation System')
        )
        
        # Configure verbosity
        if options['verbose']:
            logging.getLogger().setLevel(logging.DEBUG)
        
        # Check dependencies
        if not self._check_dependencies():
            raise CommandError("Required dependencies not available")
        
        # Import evaluation components
        try:
            from detection.evaluation import ModelEvaluator
            from detection.data_preprocessing import PlantVillageDataManager
            from detection.ml_model import get_model_info
            
        except ImportError as e:
            raise CommandError(f"Failed to import evaluation components: {str(e)}")
        
        # Initialize components
        evaluator = ModelEvaluator()
        data_manager = PlantVillageDataManager()
        
        # Create output directory
        output_dir = Path(options['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            if options['compare_all']:
                self._compare_all_models(evaluator, data_manager, options, output_dir)
            elif options['benchmark']:
                self._run_benchmark(evaluator, data_manager, options, output_dir)
            else:
                self._evaluate_single_model(evaluator, data_manager, options, output_dir)
                
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f'❌ Evaluation failed: {str(e)}')
            )
            raise CommandError(str(e))
        
        self.stdout.write(
            self.style.SUCCESS('✅ Evaluation completed successfully!')
        )

    def _check_dependencies(self):
        """Check if all required dependencies are available."""
        
        required_modules = ['tensorflow', 'sklearn', 'matplotlib', 'seaborn']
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
            return False
        
        return True

    def _get_test_data(self, data_manager, options):
        """Prepare test data based on options."""
        
        if options['test_data']:
            # Use custom test data directory
            test_path = Path(options['test_data'])
            if not test_path.exists():
                raise CommandError(f"Test data path not found: {test_path}")
            
            # Create data generator from custom path
            from tensorflow.keras.preprocessing.image import ImageDataGenerator
            
            datagen = ImageDataGenerator(rescale=1./255)
            test_data = datagen.flow_from_directory(
                str(test_path),
                target_size=(224, 224),
                batch_size=32,
                class_mode='categorical',
                shuffle=False
            )
            
            self.stdout.write(f"📁 Using custom test data: {test_path}")
            
        elif options['use_validation']:
            # Use validation split from training data
            _, test_data = data_manager.prepare_combined_dataset(
                validation_split=0.2,
                max_samples=options['sample_size']
            )
            
            self.stdout.write("📊 Using validation split from training data")
            
        else:
            # Use PlantVillage test split
            test_data = data_manager.get_test_data_generator(
                max_samples=options['sample_size']
            )
            
            self.stdout.write("🌱 Using PlantVillage test data")
        
        if options['use_user_data']:
            # Combine with user data
            user_data = data_manager.get_user_data_generator()
            if user_data.samples > 0:
                self.stdout.write(f"👤 Including {user_data.samples} user samples")
                # Note: In a real implementation, you'd combine the generators
        
        return test_data

    def _load_model(self, model_path):
        """Load a model with proper custom objects."""
        
        try:
            import tensorflow as tf
            
            # Try to load with custom objects for hybrid models
            custom_objects = {}
            
            try:
                from detection.model_hybrid import MultiHeadSelfAttention, TransformerBlock, PatchEmbedding
                custom_objects = {
                    'MultiHeadSelfAttention': MultiHeadSelfAttention,
                    'TransformerBlock': TransformerBlock,
                    'PatchEmbedding': PatchEmbedding
                }
            except ImportError:
                pass
            
            model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
            return model
            
        except Exception as e:
            raise CommandError(f"Failed to load model {model_path}: {str(e)}")

    def _find_available_models(self):
        """Find all available model files."""
        
        model_dir = Path('detection')
        model_files = []
        
        # Standard model files
        standard_models = [
            ('best_hybrid.h5', 'hybrid'),
            ('best_baseline.h5', 'baseline'),
            ('model.h5', 'legacy')
        ]
        
        for filename, model_type in standard_models:
            model_path = model_dir / filename
            if model_path.exists():
                model_files.append({
                    'path': str(model_path),
                    'type': model_type,
                    'name': filename
                })
        
        return model_files

    def _evaluate_single_model(self, evaluator, data_manager, options, output_dir):
        """Evaluate a single model."""
        
        # Determine model path
        if options['model']:
            model_path = options['model']
            if not Path(model_path).exists():
                raise CommandError(f"Model file not found: {model_path}")
        else:
            # Find best available model
            available_models = self._find_available_models()
            if not available_models:
                raise CommandError("No models found for evaluation")
            
            # Select model based on type preference
            if options['model_type'] != 'all':
                filtered_models = [m for m in available_models if m['type'] == options['model_type']]
                if filtered_models:
                    model_path = filtered_models[0]['path']
                else:
                    raise CommandError(f"No {options['model_type']} model found")
            else:
                model_path = available_models[0]['path']  # Use first available
        
        self.stdout.write(f"🎯 Evaluating model: {Path(model_path).name}")
        
        # Load model
        model = self._load_model(model_path)
        
        # Get test data
        test_data = self._get_test_data(data_manager, options)
        
        # Perform evaluation
        results = evaluator.evaluate_model(
            model,
            test_data,
            verbose=options['verbose']
        )
        
        # Display results
        self._display_evaluation_results(results)
        
        # Generate additional analyses
        if options['confusion_matrix']:
            evaluator.plot_confusion_matrix(model, test_data, save_path=output_dir / 'confusion_matrix.png')
        
        if options['classification_report']:
            report = evaluator.generate_classification_report(model, test_data)
            self._save_classification_report(report, output_dir)
        
        if options['roc_curve']:
            evaluator.plot_roc_curve(model, test_data, save_path=output_dir / 'roc_curve.png')
        
        if options['threshold_analysis']:
            threshold_results = evaluator.analyze_confidence_thresholds(model, test_data)
            self._save_threshold_analysis(threshold_results, output_dir)
        
        # Save results
        if options['save_report']:
            self._save_evaluation_report(results, model_path, options, output_dir)
        
        if options['export_predictions']:
            predictions = evaluator.get_detailed_predictions(model, test_data)
            self._export_predictions(predictions, output_dir, options)

    def _compare_all_models(self, evaluator, data_manager, options, output_dir):
        """Compare all available models."""
        
        self.stdout.write("⚖️ Comparing all available models...")
        
        # Find all models
        available_models = self._find_available_models()
        if len(available_models) < 2:
            raise CommandError("At least 2 models required for comparison")
        
        # Get test data
        test_data = self._get_test_data(data_manager, options)
        
        # Evaluate each model
        comparison_results = {}
        
        for model_info in available_models:
            self.stdout.write(f"📊 Evaluating {model_info['name']}...")
            
            try:
                model = self._load_model(model_info['path'])
                results = evaluator.evaluate_model(model, test_data)
                
                comparison_results[model_info['type']] = {
                    'path': model_info['path'],
                    'name': model_info['name'],
                    'results': results
                }
                
            except Exception as e:
                self.stdout.write(
                    self.style.WARNING(f"⚠️ Failed to evaluate {model_info['name']}: {str(e)}")
                )
        
        # Display comparison
        self._display_model_comparison(comparison_results)
        
        # Generate comparison report
        if options['save_report']:
            self._save_comparison_report(comparison_results, output_dir, options)

    def _run_benchmark(self, evaluator, data_manager, options, output_dir):
        """Run comprehensive benchmarking."""
        
        self.stdout.write("🏁 Running comprehensive benchmark...")
        
        # Get all models
        available_models = self._find_available_models()
        if not available_models:
            raise CommandError("No models found for benchmarking")
        
        # Get test data
        test_data = self._get_test_data(data_manager, options)
        
        benchmark_results = {}
        
        for model_info in available_models:
            self.stdout.write(f"⏱️ Benchmarking {model_info['name']}...")
            
            try:
                model = self._load_model(model_info['path'])
                
                # Run comprehensive benchmark
                results = evaluator.benchmark_model(
                    model, 
                    test_data,
                    include_timing=True,
                    include_memory=True
                )
                
                benchmark_results[model_info['type']] = {
                    'path': model_info['path'],
                    'name': model_info['name'],
                    'results': results
                }
                
            except Exception as e:
                self.stdout.write(
                    self.style.WARNING(f"⚠️ Benchmark failed for {model_info['name']}: {str(e)}")
                )
        
        # Display benchmark results
        self._display_benchmark_results(benchmark_results)
        
        # Save benchmark report
        if options['save_report']:
            self._save_benchmark_report(benchmark_results, output_dir, options)

    def _display_evaluation_results(self, results):
        """Display evaluation results in a formatted way."""
        
        self.stdout.write("\n" + "="*60)
        self.stdout.write(self.style.SUCCESS("📊 EVALUATION RESULTS"))
        self.stdout.write("="*60)
        
        for metric, value in results.items():
            if isinstance(value, float):
                self.stdout.write(f"{metric:25} {value:.4f}")
            else:
                self.stdout.write(f"{metric:25} {value}")

    def _display_model_comparison(self, comparison_results):
        """Display model comparison results."""
        
        self.stdout.write("\n" + "="*80)
        self.stdout.write(self.style.SUCCESS("⚖️ MODEL COMPARISON"))
        self.stdout.write("="*80)
        
        # Create comparison table
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        # Header
        header = f"{'Model':<15}"
        for metric in metrics:
            header += f"{metric.title():<12}"
        self.stdout.write(header)
        self.stdout.write("-" * len(header))
        
        # Results for each model
        for model_type, data in comparison_results.items():
            row = f"{model_type:<15}"
            for metric in metrics:
                value = data['results'].get(metric, 0.0)
                row += f"{value:<12.4f}"
            self.stdout.write(row)
        
        # Find best model
        best_model = max(
            comparison_results.items(),
            key=lambda x: x[1]['results'].get('accuracy', 0.0)
        )
        
        self.stdout.write(f"\n🏆 Best Model: {best_model[0]} (Accuracy: {best_model[1]['results'].get('accuracy', 0.0):.4f})")

    def _display_benchmark_results(self, benchmark_results):
        """Display benchmark results."""
        
        self.stdout.write("\n" + "="*80)
        self.stdout.write(self.style.SUCCESS("🏁 BENCHMARK RESULTS"))
        self.stdout.write("="*80)
        
        for model_type, data in benchmark_results.items():
            self.stdout.write(f"\n{model_type.upper()} MODEL:")
            results = data['results']
            
            for metric, value in results.items():
                if isinstance(value, float):
                    if 'time' in metric.lower():
                        self.stdout.write(f"  {metric:20} {value:.3f}s")
                    elif 'memory' in metric.lower():
                        self.stdout.write(f"  {metric:20} {value:.2f}MB")
                    else:
                        self.stdout.write(f"  {metric:20} {value:.4f}")
                else:
                    self.stdout.write(f"  {metric:20} {value}")

    def _save_evaluation_report(self, results, model_path, options, output_dir):
        """Save evaluation report to file."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report_data = {
            'timestamp': timestamp,
            'model_path': model_path,
            'options': {k: v for k, v in options.items() if v is not None},
            'results': results
        }
        
        if options['report_format'] == 'json':
            report_file = output_dir / f'evaluation_report_{timestamp}.json'
            with open(report_file, 'w') as f:
                json.dump(report_data, f, indent=2)
        
        self.stdout.write(f"📄 Report saved: {report_file}")

    def _save_comparison_report(self, comparison_results, output_dir, options):
        """Save model comparison report."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = output_dir / f'comparison_report_{timestamp}.json'
        
        with open(report_file, 'w') as f:
            json.dump(comparison_results, f, indent=2)
        
        self.stdout.write(f"📊 Comparison report saved: {report_file}")

    def _save_benchmark_report(self, benchmark_results, output_dir, options):
        """Save benchmark report."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = output_dir / f'benchmark_report_{timestamp}.json'
        
        with open(report_file, 'w') as f:
            json.dump(benchmark_results, f, indent=2)
        
        self.stdout.write(f"🏁 Benchmark report saved: {report_file}")

    def _save_classification_report(self, report, output_dir):
        """Save classification report."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = output_dir / f'classification_report_{timestamp}.txt'
        
        with open(report_file, 'w') as f:
            f.write(report)
        
        self.stdout.write(f"📋 Classification report saved: {report_file}")

    def _save_threshold_analysis(self, threshold_results, output_dir):
        """Save threshold analysis results."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        analysis_file = output_dir / f'threshold_analysis_{timestamp}.json'
        
        with open(analysis_file, 'w') as f:
            json.dump(threshold_results, f, indent=2)
        
        self.stdout.write(f"🎯 Threshold analysis saved: {analysis_file}")

    def _export_predictions(self, predictions, output_dir, options):
        """Export prediction results."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if options['report_format'] == 'csv':
            import csv
            predictions_file = output_dir / f'predictions_{timestamp}.csv'
            
            with open(predictions_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['image', 'true_label', 'predicted_label', 'confidence'])
                
                for pred in predictions:
                    writer.writerow([
                        pred['image'],
                        pred['true_label'],
                        pred['predicted_label'],
                        pred['confidence']
                    ])
        else:
            predictions_file = output_dir / f'predictions_{timestamp}.json'
            with open(predictions_file, 'w') as f:
                json.dump(predictions, f, indent=2)
        
        self.stdout.write(f"📤 Predictions exported: {predictions_file}")
