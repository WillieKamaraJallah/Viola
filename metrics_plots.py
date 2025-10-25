"""
Additional metrics and analysis plots for ML models.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import logging
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

class MetricsPlotter:
    """Class for creating detailed metrics and analysis plots."""
    
    def __init__(self, output_dir: str = "reports/figures"):
        """Initialize metrics plotter with output directory."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Set up matplotlib parameters
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12
        
    def plot_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 class_names: Optional[List[str]] = None,
                                 title: str = "Classification Report") -> str:
        """Create and save classification report heatmap."""
        self.logger.info("Creating classification report plot")
        
        # Get classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        
        # Prepare data for heatmap
        metrics = ['precision', 'recall', 'f1-score']
        classes = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
        
        if class_names:
            classes = class_names[:len(classes)]
        
        # Create matrix for heatmap
        matrix = np.zeros((len(metrics), len(classes)))
        for i, metric in enumerate(metrics):
            for j, class_name in enumerate(classes):
                if class_name in report:
                    matrix[i, j] = report[class_name][metric]
        
        # Create heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=classes, yticklabels=metrics)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Classes', fontsize=12)
        plt.ylabel('Metrics', fontsize=12)
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "classification_report.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Classification report saved to {filename}")
        return str(filename)
    
    def plot_prediction_distribution(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   title: str = "Prediction Distribution") -> str:
        """Create and save prediction distribution plot."""
        self.logger.info("Creating prediction distribution plot")
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # True labels distribution
        unique_true, counts_true = np.unique(y_true, return_counts=True)
        ax1.bar(unique_true, counts_true, alpha=0.7, color='skyblue', label='True Labels')
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Count')
        ax1.set_title('True Labels Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Predicted labels distribution
        unique_pred, counts_pred = np.unique(y_pred, return_counts=True)
        ax2.bar(unique_pred, counts_pred, alpha=0.7, color='lightcoral', label='Predicted Labels')
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Count')
        ax2.set_title('Predicted Labels Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "prediction_distribution.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Prediction distribution saved to {filename}")
        return str(filename)
    
    def plot_error_analysis(self, y_true: np.ndarray, y_pred: np.ndarray,
                          X_test: Optional[np.ndarray] = None,
                          feature_names: Optional[List[str]] = None,
                          title: str = "Error Analysis") -> str:
        """Create and save error analysis plot."""
        self.logger.info("Creating error analysis plot")
        
        # Calculate errors
        errors = y_true != y_pred
        error_rate = np.mean(errors)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Error rate by class
        unique_classes = np.unique(y_true)
        error_by_class = []
        for cls in unique_classes:
            class_mask = y_true == cls
            class_errors = np.sum((y_true == cls) & errors)
            class_total = np.sum(class_mask)
            error_by_class.append(class_errors / class_total if class_total > 0 else 0)
        
        axes[0, 0].bar(unique_classes, error_by_class, alpha=0.7, color='red')
        axes[0, 0].set_xlabel('Class')
        axes[0, 0].set_ylabel('Error Rate')
        axes[0, 0].set_title('Error Rate by Class')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Confusion matrix for errors
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=axes[0, 1])
        axes[0, 1].set_title('Confusion Matrix')
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('True')
        
        # Error distribution
        axes[1, 0].hist(errors.astype(int), bins=2, alpha=0.7, color='orange')
        axes[1, 0].set_xlabel('Error (0=Correct, 1=Error)')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title(f'Error Distribution (Rate: {error_rate:.3f})')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Overall accuracy
        accuracy = 1 - error_rate
        axes[1, 1].pie([accuracy, error_rate], labels=['Correct', 'Error'], 
                      autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'])
        axes[1, 1].set_title('Overall Accuracy')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "error_analysis.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Error analysis saved to {filename}")
        return str(filename)
    
    def plot_model_comparison(self, models_metrics: Dict[str, Dict[str, float]],
                            title: str = "Model Comparison") -> str:
        """Create and save model comparison plot."""
        self.logger.info("Creating model comparison plot")
        
        # Prepare data
        models = list(models_metrics.keys())
        metrics = list(next(iter(models_metrics.values())).keys())
        
        # Create comparison matrix
        comparison_data = []
        for model in models:
            for metric in metrics:
                comparison_data.append({
                    'Model': model,
                    'Metric': metric,
                    'Score': models_metrics[model][metric]
                })
        
        df = pd.DataFrame(comparison_data)
        
        # Create grouped bar plot
        plt.figure(figsize=(12, 8))
        sns.barplot(data=df, x='Metric', y='Score', hue='Model')
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Metrics', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend(title='Models', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "model_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Model comparison saved to {filename}")
        return str(filename)
    
    def create_detailed_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                             y_proba: Optional[np.ndarray] = None,
                             class_names: Optional[List[str]] = None,
                             X_test: Optional[np.ndarray] = None,
                             feature_names: Optional[List[str]] = None) -> Dict[str, str]:
        """Create detailed analysis report with multiple plots."""
        self.logger.info("Creating detailed analysis report")
        
        report_files = {}
        
        # Classification report
        report_files['classification_report'] = self.plot_classification_report(
            y_true, y_pred, class_names
        )
        
        # Prediction distribution
        report_files['prediction_distribution'] = self.plot_prediction_distribution(
            y_true, y_pred
        )
        
        # Error analysis
        report_files['error_analysis'] = self.plot_error_analysis(
            y_true, y_pred, X_test, feature_names
        )
        
        self.logger.info(f"Detailed report created with {len(report_files)} plots")
        return report_files

