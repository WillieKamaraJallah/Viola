"""
Main visualization class for ML model results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import learning_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ModelVisualizer:
    """Main class for creating model visualization plots."""
    
    def __init__(self, output_dir: str = "reports/figures"):
        """Initialize visualizer with output directory."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Set up matplotlib parameters
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
        
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            class_names: Optional[List[str]] = None,
                            title: str = "Confusion Matrix") -> str:
        """Create and save confusion matrix plot."""
        self.logger.info("Creating confusion matrix plot")
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "confusion_matrix.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Confusion matrix saved to {filename}")
        return str(filename)
    
    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                      title: str = "ROC Curve") -> str:
        """Create and save ROC curve plot."""
        self.logger.info("Creating ROC curve plot")
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "roc_curve.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"ROC curve saved to {filename}")
        return str(filename)
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                                  title: str = "Precision-Recall Curve") -> str:
        """Create and save precision-recall curve plot."""
        self.logger.info("Creating precision-recall curve plot")
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AUC = {pr_auc:.2f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "precision_recall_curve.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Precision-recall curve saved to {filename}")
        return str(filename)
    
    def plot_feature_importance(self, feature_names: List[str], 
                              importance_values: np.ndarray,
                              title: str = "Feature Importance") -> str:
        """Create and save feature importance plot."""
        self.logger.info("Creating feature importance plot")
        
        # Sort features by importance
        indices = np.argsort(importance_values)[::-1]
        sorted_features = [feature_names[i] for i in indices]
        sorted_importance = importance_values[indices]
        
        plt.figure(figsize=(12, 8))
        bars = plt.bar(range(len(sorted_features)), sorted_importance)
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xticks(range(len(sorted_features)), sorted_features, rotation=45, ha='right')
        
        # Color bars by importance
        colors = plt.cm.viridis(np.linspace(0, 1, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "feature_importance.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Feature importance plot saved to {filename}")
        return str(filename)
    
    def plot_learning_curve(self, model, X: np.ndarray, y: np.ndarray,
                          title: str = "Learning Curve") -> str:
        """Create and save learning curve plot."""
        self.logger.info("Creating learning curve plot")
        
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, n_jobs=-1, 
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(12, 8))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, 
                        train_mean + train_std, alpha=0.1, color='blue')
        
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, 
                        val_mean + val_std, alpha=0.1, color='red')
        
        plt.xlabel('Training Set Size', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "learning_curve.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Learning curve saved to {filename}")
        return str(filename)
    
    def plot_metrics_summary(self, metrics: Dict[str, float],
                           title: str = "Model Metrics Summary") -> str:
        """Create and save metrics summary bar plot."""
        self.logger.info("Creating metrics summary plot")
        
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        plt.figure(figsize=(12, 8))
        bars = plt.bar(metric_names, metric_values)
        plt.xlabel('Metrics', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Color bars
        colors = plt.cm.Set3(np.linspace(0, 1, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save plot
        filename = self.output_dir / "metrics_summary.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Metrics summary saved to {filename}")
        return str(filename)
    
    def create_model_report(self, model, X_test: np.ndarray, y_test: np.ndarray,
                          y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None,
                          feature_names: Optional[List[str]] = None,
                          metrics: Optional[Dict[str, float]] = None) -> Dict[str, str]:
        """Create comprehensive model visualization report."""
        self.logger.info("Creating comprehensive model report")
        
        report_files = {}
        
        # Confusion Matrix
        class_names = [f"Class {i}" for i in range(len(np.unique(y_test)))]
        report_files['confusion_matrix'] = self.plot_confusion_matrix(
            y_test, y_pred, class_names
        )
        
        # ROC Curve (if probabilities available)
        if y_proba is not None:
            report_files['roc_curve'] = self.plot_roc_curve(y_test, y_proba)
            report_files['precision_recall_curve'] = self.plot_precision_recall_curve(
                y_test, y_proba
            )
        
        # Feature Importance (if model supports it)
        if hasattr(model, 'feature_importances_') and feature_names is not None:
            report_files['feature_importance'] = self.plot_feature_importance(
                feature_names, model.feature_importances_
            )
        
        # Learning Curve
        report_files['learning_curve'] = self.plot_learning_curve(model, X_test, y_test)
        
        # Metrics Summary
        if metrics:
            report_files['metrics_summary'] = self.plot_metrics_summary(metrics)
        
        self.logger.info(f"Model report created with {len(report_files)} visualizations")
        return report_files

