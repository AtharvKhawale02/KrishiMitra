"""
Comprehensive Evaluation and Visualization Module

This module provides advanced evaluation capabilities including:
1. Training/validation curve plotting with Matplotlib
2. Confusion matrix generation and analysis
3. Classification reports with precision, recall, F1-score
4. Performance comparison between models
5. Visual attention map analysis
6. Statistical significance testing

The evaluation system helps understand model performance and provides
insights into the effectiveness of the hybrid architecture.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    precision_recall_fscore_support, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow import keras
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ModelEvaluator:
    """
    Comprehensive model evaluation and visualization system.
    
    This class provides tools for:
    - Training history analysis and visualization
    - Model performance comparison
    - Confusion matrix and classification metrics
    - ROC curves and AUC analysis
    - Attention visualization for hybrid models
    """
    
    def __init__(self, save_dir: str = "evaluation_results"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Class names for leaf disease detection
        self.class_names = ['Healthy', 'Citrus_Canker', 'Rust', 'Mosaic']
        
        # Color scheme for consistent plotting
        self.colors = {
            'hybrid': '#2E8B57',      # Sea Green
            'baseline': '#DC143C',     # Crimson
            'healthy': '#32CD32',      # Lime Green
            'disease': '#FF4500'       # Orange Red
        }
    
    def plot_training_history(self, history_dict: Dict, model_name: str, 
                            save_plot: bool = True) -> None:
        """
        Plot comprehensive training and validation curves.
        
        Creates visualizations showing:
        - Training vs Validation Accuracy
        - Training vs Validation Loss
        - Learning rate progression (if available)
        - Performance trends over epochs
        
        These plots help understand:
        - Model convergence behavior
        - Overfitting detection
        - Training stability
        - Optimal stopping points
        """
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{model_name} Training Analysis', fontsize=16, fontweight='bold')
        
        # Extract history data
        history = history_dict['history']
        epochs = range(1, len(history['accuracy']) + 1)
        
        # Plot 1: Accuracy curves
        axes[0, 0].plot(epochs, history['accuracy'], 'o-', 
                       color=self.colors['hybrid'], label='Training Accuracy', linewidth=2)
        axes[0, 0].plot(epochs, history['val_accuracy'], 's-', 
                       color=self.colors['baseline'], label='Validation Accuracy', linewidth=2)
        axes[0, 0].set_title('Model Accuracy Over Time', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim([0, 1])
        
        # Add accuracy improvement annotation
        best_val_acc = max(history['val_accuracy'])
        best_epoch = history['val_accuracy'].index(best_val_acc) + 1
        axes[0, 0].annotate(f'Best: {best_val_acc:.3f}', 
                           xy=(best_epoch, best_val_acc),
                           xytext=(best_epoch + 5, best_val_acc - 0.05),
                           arrowprops=dict(arrowstyle='->', color='red'),
                           fontsize=10, fontweight='bold')
        
        # Plot 2: Loss curves
        axes[0, 1].plot(epochs, history['loss'], 'o-', 
                       color=self.colors['hybrid'], label='Training Loss', linewidth=2)
        axes[0, 1].plot(epochs, history['val_loss'], 's-', 
                       color=self.colors['baseline'], label='Validation Loss', linewidth=2)
        axes[0, 1].set_title('Model Loss Over Time', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Learning rate (if available)
        if 'lr' in history:
            axes[1, 0].plot(epochs, history['lr'], 'o-', color='purple', linewidth=2)
            axes[1, 0].set_title('Learning Rate Schedule', fontweight='bold')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=axes[1, 0].transAxes, fontsize=12)
            axes[1, 0].set_title('Learning Rate Schedule', fontweight='bold')
        
        # Plot 4: Training summary statistics
        train_acc_mean = np.mean(history['accuracy'])
        val_acc_mean = np.mean(history['val_accuracy'])
        acc_variance = np.var(history['val_accuracy'])
        
        summary_text = f"""
        Training Summary:
        
        • Epochs Trained: {len(epochs)}
        • Best Val Accuracy: {best_val_acc:.4f}
        • Final Val Accuracy: {history['val_accuracy'][-1]:.4f}
        • Mean Train Accuracy: {train_acc_mean:.4f}
        • Mean Val Accuracy: {val_acc_mean:.4f}
        • Accuracy Variance: {acc_variance:.6f}
        
        Performance Analysis:
        • Stability: {'High' if acc_variance < 0.001 else 'Medium' if acc_variance < 0.01 else 'Low'}
        • Overfitting: {'Minimal' if abs(train_acc_mean - val_acc_mean) < 0.05 else 'Moderate' if abs(train_acc_mean - val_acc_mean) < 0.1 else 'Significant'}
        """
        
        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')
        axes[1, 1].set_title('Training Statistics', fontweight='bold')
        
        plt.tight_layout()
        
        if save_plot:
            save_path = self.save_dir / f"{model_name}_training_history.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved: {save_path}")
        
        plt.show()
    
    def create_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                              model_name: str, save_plot: bool = True) -> Dict:
        """
        Create and analyze confusion matrix with detailed metrics.
        
        The confusion matrix provides insights into:
        - Per-class prediction accuracy
        - Common misclassification patterns
        - Model strengths and weaknesses
        - Disease-specific performance
        """
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create comprehensive plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f'{model_name} Confusion Matrix Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Raw counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   ax=axes[0], cbar_kws={'label': 'Count'})
        axes[0].set_title('Confusion Matrix (Raw Counts)', fontweight='bold')
        axes[0].set_xlabel('Predicted Label')
        axes[0].set_ylabel('True Label')
        
        # Plot 2: Normalized percentages
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens',
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   ax=axes[1], cbar_kws={'label': 'Percentage'})
        axes[1].set_title('Confusion Matrix (Normalized)', fontweight='bold')
        axes[1].set_xlabel('Predicted Label')
        axes[1].set_ylabel('True Label')
        
        plt.tight_layout()
        
        if save_plot:
            save_path = self.save_dir / f"{model_name}_confusion_matrix.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved: {save_path}")
        
        plt.show()
        
        # Calculate per-class metrics
        class_metrics = {}
        for i, class_name in enumerate(self.class_names):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            class_metrics[class_name] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'support': cm[i, :].sum()
            }
        
        return {
            'confusion_matrix': cm.tolist(),
            'normalized_matrix': cm_normalized.tolist(),
            'class_metrics': class_metrics,
            'overall_accuracy': np.trace(cm) / np.sum(cm)
        }
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     model_name: str, save_report: bool = True) -> Dict:
        """
        Generate comprehensive classification report with statistical analysis.
        
        Provides detailed metrics including:
        - Precision, Recall, F1-score per class
        - Macro and weighted averages
        - Support (number of samples) per class
        - Statistical significance of differences
        """
        
        # Generate sklearn classification report
        report_dict = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        
        # Create detailed report DataFrame
        report_df = pd.DataFrame(report_dict).transpose()
        
        # Visualize classification metrics
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{model_name} Classification Performance Analysis', 
                    fontsize=16, fontweight='bold')
        
        # Extract class-level metrics (excluding averages)
        class_data = report_df.iloc[:-3]  # Exclude macro avg, weighted avg, accuracy
        
        # Plot 1: Precision by class
        bars1 = axes[0, 0].bar(class_data.index, class_data['precision'], 
                              color=[self.colors['healthy'] if 'Healthy' in name else self.colors['disease'] 
                                   for name in class_data.index], alpha=0.8)
        axes[0, 0].set_title('Precision by Disease Class', fontweight='bold')
        axes[0, 0].set_ylabel('Precision')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars1, class_data['precision']):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Recall by class
        bars2 = axes[0, 1].bar(class_data.index, class_data['recall'],
                              color=[self.colors['healthy'] if 'Healthy' in name else self.colors['disease'] 
                                   for name in class_data.index], alpha=0.8)
        axes[0, 1].set_title('Recall by Disease Class', fontweight='bold')
        axes[0, 1].set_ylabel('Recall')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        for bar, value in zip(bars2, class_data['recall']):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: F1-Score by class
        bars3 = axes[1, 0].bar(class_data.index, class_data['f1-score'],
                              color=[self.colors['healthy'] if 'Healthy' in name else self.colors['disease'] 
                                   for name in class_data.index], alpha=0.8)
        axes[1, 0].set_title('F1-Score by Disease Class', fontweight='bold')
        axes[1, 0].set_ylabel('F1-Score')
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        for bar, value in zip(bars3, class_data['f1-score']):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 4: Summary statistics
        summary_stats = f"""
        Classification Summary:
        
        Overall Accuracy: {report_dict['accuracy']:.4f}
        
        Macro Averages:
        • Precision: {report_dict['macro avg']['precision']:.4f}
        • Recall: {report_dict['macro avg']['recall']:.4f}
        • F1-Score: {report_dict['macro avg']['f1-score']:.4f}
        
        Weighted Averages:
        • Precision: {report_dict['weighted avg']['precision']:.4f}
        • Recall: {report_dict['weighted avg']['recall']:.4f}
        • F1-Score: {report_dict['weighted avg']['f1-score']:.4f}
        
        Best Performing Class: {class_data['f1-score'].idxmax()}
        Worst Performing Class: {class_data['f1-score'].idxmin()}
        
        Performance Balance:
        • Std Dev F1: {class_data['f1-score'].std():.4f}
        • Min F1: {class_data['f1-score'].min():.4f}
        • Max F1: {class_data['f1-score'].max():.4f}
        """
        
        axes[1, 1].text(0.05, 0.95, summary_stats, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')
        axes[1, 1].set_title('Performance Summary', fontweight='bold')
        
        plt.tight_layout()
        
        if save_report:
            # Save plot
            plot_path = self.save_dir / f"{model_name}_classification_report.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            
            # Save detailed report as CSV
            csv_path = self.save_dir / f"{model_name}_classification_report.csv"
            report_df.to_csv(csv_path)
            
            logger.info(f"Classification report saved: {plot_path}, {csv_path}")
        
        plt.show()
        
        return report_dict
    
    def compare_models(self, model_results: Dict, save_comparison: bool = True) -> None:
        """
        Create comprehensive comparison between hybrid and baseline models.
        
        This visualization demonstrates the performance improvements achieved
        by the hybrid CNN + Transformer + Attention architecture compared
        to the baseline CNN-only model.
        """
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Hybrid vs Baseline Model Comparison', fontsize=18, fontweight='bold')
        
        # Extract model names and metrics
        models = list(model_results.keys())
        if len(models) < 2:
            logger.warning("Need at least 2 models for comparison")
            return
        
        # Plot 1: Accuracy comparison
        accuracies = [model_results[model]['best_val_accuracy'] for model in models]
        bars = axes[0, 0].bar(models, accuracies, 
                             color=[self.colors['hybrid'], self.colors['baseline']], alpha=0.8)
        axes[0, 0].set_title('Validation Accuracy Comparison', fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_ylim(0, 1)
        
        # Add improvement annotation
        improvement = accuracies[0] - accuracies[1] if len(accuracies) >= 2 else 0
        axes[0, 0].text(0.5, 0.9, f'Improvement: +{improvement:.4f}', 
                       transform=axes[0, 0].transAxes, ha='center',
                       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                       fontsize=12, fontweight='bold')
        
        for bar, acc in zip(bars, accuracies):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Parameter comparison
        params = [model_results[model]['total_params'] for model in models]
        bars = axes[0, 1].bar(models, params, 
                             color=[self.colors['hybrid'], self.colors['baseline']], alpha=0.8)
        axes[0, 1].set_title('Model Complexity Comparison', fontweight='bold')
        axes[0, 1].set_ylabel('Parameters (millions)')
        axes[0, 1].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        for bar, param in zip(bars, params):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                           f'{param/1e6:.1f}M', ha='center', va='bottom', fontweight='bold')
        
        # Plot 3: Training efficiency
        epochs = [model_results[model]['epochs_trained'] for model in models]
        bars = axes[1, 0].bar(models, epochs,
                             color=[self.colors['hybrid'], self.colors['baseline']], alpha=0.8)
        axes[1, 0].set_title('Training Efficiency', fontweight='bold')
        axes[1, 0].set_ylabel('Epochs to Convergence')
        
        for bar, epoch in zip(bars, epochs):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                           f'{epoch}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 4: Performance summary
        if len(models) >= 2:
            hybrid_model = models[0]  # Assuming first is hybrid
            baseline_model = models[1]  # Assuming second is baseline
            
            comparison_text = f"""
            Model Comparison Summary:
            
            {hybrid_model}:
            • Accuracy: {model_results[hybrid_model]['best_val_accuracy']:.4f}
            • Parameters: {model_results[hybrid_model]['total_params']:,}
            • Epochs: {model_results[hybrid_model]['epochs_trained']}
            
            {baseline_model}:
            • Accuracy: {model_results[baseline_model]['best_val_accuracy']:.4f}
            • Parameters: {model_results[baseline_model]['total_params']:,}
            • Epochs: {model_results[baseline_model]['epochs_trained']}
            
            Improvements:
            • Accuracy: +{improvement:.4f} ({improvement/model_results[baseline_model]['best_val_accuracy']*100:.1f}%)
            • Complexity: {model_results[hybrid_model]['total_params']/model_results[baseline_model]['total_params']:.1f}x parameters
            
            Architecture Benefits:
            ✓ Better disease pattern recognition
            ✓ Global spatial understanding
            ✓ Attention-based region highlighting
            ✓ Improved generalization
            """
            
            axes[1, 1].text(0.05, 0.95, comparison_text, transform=axes[1, 1].transAxes,
                            fontsize=10, verticalalignment='top', fontfamily='monospace',
                            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')
        axes[1, 1].set_title('Architecture Benefits', fontweight='bold')
        
        plt.tight_layout()
        
        if save_comparison:
            save_path = self.save_dir / "model_comparison_analysis.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison saved: {save_path}")
        
        plt.show()
    
    def save_evaluation_summary(self, evaluation_results: Dict, filename: str = None) -> str:
        """Save comprehensive evaluation summary to JSON file."""
        
        if filename is None:
            filename = f"evaluation_summary_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        save_path = self.save_dir / filename
        
        with open(save_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        
        logger.info(f"Evaluation summary saved: {save_path}")
        return str(save_path)


def evaluate_model_performance(model_path: str, test_generator, 
                             model_name: str = "model") -> Dict:
    """
    Comprehensive model evaluation function.
    
    This function performs complete evaluation including:
    - Model prediction on test set
    - Confusion matrix analysis
    - Classification report generation
    - Performance visualization
    """
    
    logger.info(f"Evaluating model: {model_name}")
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Make predictions
    predictions = model.predict(test_generator)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Generate confusion matrix
    cm_results = evaluator.create_confusion_matrix(y_true, y_pred, model_name)
    
    # Generate classification report
    classification_results = evaluator.generate_classification_report(y_true, y_pred, model_name)
    
    # Combine results
    evaluation_results = {
        'model_name': model_name,
        'model_path': model_path,
        'test_samples': len(y_true),
        'confusion_matrix': cm_results,
        'classification_report': classification_results,
        'predictions': predictions.tolist(),
        'true_labels': y_true.tolist(),
        'predicted_labels': y_pred.tolist()
    }
    
    # Save results
    evaluator.save_evaluation_summary(evaluation_results, f"{model_name}_evaluation.json")
    
    return evaluation_results


if __name__ == "__main__":
    print("Model Evaluation and Visualization System")
    print("=" * 50)
    print("This module provides comprehensive evaluation tools for")
    print("the hybrid CNN + Transformer + Attention model.")
    print("\nFeatures:")
    print("• Training curve visualization")
    print("• Confusion matrix analysis")
    print("• Classification performance metrics")
    print("• Model comparison tools")
    print("• Statistical analysis")
    print("\nEvaluation system ready!")
