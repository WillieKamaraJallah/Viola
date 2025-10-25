#!/usr/bin/env python3
"""
Main script to run the complete machine learning pipeline with comprehensive visualizations.
This script orchestrates the entire ML workflow from data loading to model evaluation and visualization.
"""

import os
import sys
import logging
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import project modules
from config.reader import read_config
from config.schemas import PipelineConfig, DataConfig, PathsConfig
from scripts.data_processing import preprocess_data, load_data as load_raw_data
from scripts.train_model import train_model
from scripts.evaluate_model import evaluate_model
from scripts.utils import (
    create_directory, 
    save_json, 
    validate_dataframe,
    save_model_version
)
from model.visualization import ModelVisualizer, MetricsPlotter

# Set up logging
def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Set up logging configuration."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        create_directory(os.path.dirname(log_file))
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )

class MLPipeline:
    """Main ML Pipeline orchestrator."""
    
    def __init__(self, config_path: str):
        """Initialize pipeline with configuration."""
        self.config_path = config_path
        self.config = self._load_config()
        self.logger = logging.getLogger(__name__)
        
        # Create necessary directories
        self._create_directories()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load and validate configuration."""
        self.logger.info(f"Loading configuration from {self.config_path}")
        config = read_config(self.config_path, validate=True)
        return config
    
    def _create_directories(self) -> None:
        """Create necessary directories for outputs."""
        paths = self.config.get('paths', {})
        
        directories = [
            paths.get('reports_dir', 'reports'),
            paths.get('figures_dir', 'reports/figures'),
            paths.get('models_dir', 'models'),
            'logs',
            'data/processed'
        ]
        
        for directory in directories:
            create_directory(directory)
            self.logger.info(f"Created directory: {directory}")
    
    def load_data(self) -> pd.DataFrame:
        """Load raw data from configured path."""
        data_path = self.config['paths']['raw_data']
        self.logger.info(f"Loading data from {data_path}")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        df = pd.read_csv(data_path)
        self.logger.info(f"Loaded data shape: {df.shape}")
        
        # Validate data
        validate_dataframe(df, self.config)
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the data."""
        self.logger.info("Starting data preprocessing")
        
        # Apply preprocessing
        processed_df = preprocess_data(df, self.config.get('data', {}))
        
        # Save processed data
        processed_path = self.config['paths']['processed_data']
        processed_df.to_csv(processed_path, index=False)
        self.logger.info(f"Saved processed data to {processed_path}")
        
        return processed_df
    
    def train_model(self, df: pd.DataFrame) -> Any:
        """Train the machine learning model."""
        self.logger.info("Starting model training")
        
        # Prepare features and target
        target_column = self.config['data']['target_column']
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in data")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        self.logger.info(f"Training data shape: X={X.shape}, y={y.shape}")
        
        # Train model
        model = train_model(X, y)
        
        # Save model
        models_dir = self.config['paths'].get('models_dir', 'models')
        model_path = save_model_version(model, models_dir, self.config)
        self.logger.info(f"Saved model to {model_path}")
        
        return model
    
    def evaluate_model(self, model: Any, df: pd.DataFrame) -> tuple[Dict[str, float], Dict[str, str]]:
        """Evaluate the trained model with comprehensive visualizations."""
        self.logger.info("Starting model evaluation with visualizations")
        
        # Prepare test data
        target_column = self.config['data']['target_column']
        X_test = df.drop(columns=[target_column])
        y_test = df[target_column]
        
        # Get visualization settings
        viz_config = self.config.get('visualization', {})
        viz_enabled = viz_config.get('enabled', True)
        output_dir = viz_config.get('output_dir', 'reports/figures')
        
        # Evaluate model with visualizations
        if viz_enabled:
            metrics, visualizations = evaluate_model(
                model, X_test, y_test,
                output_dir=output_dir,
                feature_names=list(X_test.columns),
                create_visualizations=True
            )
        else:
            metrics, visualizations = evaluate_model(
                model, X_test, y_test,
                create_visualizations=False
            )
        
        # Save evaluation results
        reports_dir = self.config['paths']['reports_dir']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = f"{reports_dir}/evaluation_results_{timestamp}.json"
        save_json(metrics, results_path)
        self.logger.info(f"Saved evaluation results to {results_path}")
        
        # Save visualization summary
        if visualizations:
            viz_summary_path = f"{reports_dir}/visualization_summary_{timestamp}.json"
            save_json(visualizations, viz_summary_path)
            self.logger.info(f"Saved visualization summary to {viz_summary_path}")
        
        return metrics, visualizations
    
    def run_pipeline(self) -> Dict[str, Any]:
        """Run the complete ML pipeline with visualizations."""
        self.logger.info("Starting ML Pipeline with Visualizations")
        start_time = datetime.now()
        timestamp = start_time.strftime("%Y%m%d_%H%M%S")
        
        try:
            # Step 1: Load data
            self.logger.info("="*50)
            self.logger.info("STEP 1: Loading Data")
            self.logger.info("="*50)
            raw_data = self.load_data()
            
            # Step 2: Preprocess data
            self.logger.info("="*50)
            self.logger.info("STEP 2: Preprocessing Data")
            self.logger.info("="*50)
            processed_data = self.preprocess_data(raw_data)
            
            # Step 3: Train model
            self.logger.info("="*50)
            self.logger.info("STEP 3: Training Model")
            self.logger.info("="*50)
            model = self.train_model(processed_data)
            
            # Step 4: Evaluate model with visualizations
            self.logger.info("="*50)
            self.logger.info("STEP 4: Evaluating Model & Creating Visualizations")
            self.logger.info("="*50)
            metrics, visualizations = self.evaluate_model(model, processed_data)
            
            # Step 5: Create additional visualizations if enabled
            viz_config = self.config.get('visualization', {})
            if viz_config.get('enabled', True):
                self.logger.info("="*50)
                self.logger.info("STEP 5: Creating Additional Visualizations")
                self.logger.info("="*50)
                self._create_additional_visualizations(model, processed_data, metrics, timestamp)
            
            # Pipeline summary
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            summary = {
                'pipeline_status': 'completed',
                'start_time': start_time.isoformat(),
                'end_time': end_time.isoformat(),
                'duration_seconds': duration,
                'data_shape': processed_data.shape,
                'model_metrics': metrics,
                'visualizations_created': len(visualizations),
                'visualization_files': list(visualizations.keys()) if visualizations else []
            }
            
            # Save pipeline summary
            reports_dir = self.config['paths']['reports_dir']
            summary_path = f"{reports_dir}/pipeline_summary_{timestamp}.json"
            save_json(summary, summary_path)
            
            self.logger.info("="*50)
            self.logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info("="*50)
            self.logger.info(f"Duration: {duration:.2f} seconds")
            self.logger.info(f"Data shape: {processed_data.shape}")
            self.logger.info(f"Visualizations created: {len(visualizations)}")
            self.logger.info(f"Final metrics: {metrics}")
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise
    
    def _create_additional_visualizations(self, model: Any, df: pd.DataFrame, 
                                        metrics: Dict[str, float], timestamp: str) -> None:
        """Create additional visualizations based on configuration."""
        try:
            # Get visualization settings
            viz_config = self.config.get('visualization', {})
            output_dir = viz_config.get('output_dir', 'reports/figures')
            plot_settings = viz_config.get('plot_settings', {})
            
            # Initialize visualizers
            model_viz = ModelVisualizer(output_dir)
            metrics_viz = MetricsPlotter(output_dir)
            
            # Prepare data
            target_column = self.config['data']['target_column']
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            # Create predictions for additional plots
            y_pred = model.predict(X)
            y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
            
            # Create additional visualizations based on configuration
            create_plots = viz_config.get('create_plots', {})
            
            additional_files = {}
            
            # Feature importance plot (if supported by model)
            if (create_plots.get('feature_importance', True) and 
                hasattr(model, 'feature_importances_')):
                try:
                    additional_files['feature_importance'] = model_viz.plot_feature_importance(
                        list(X.columns), model.feature_importances_
                    )
                except Exception as e:
                    self.logger.warning(f"Could not create feature importance plot: {e}")
            
            # Learning curve
            if create_plots.get('learning_curve', True):
                try:
                    additional_files['learning_curve'] = model_viz.plot_learning_curve(
                        model, X, y
                    )
                except Exception as e:
                    self.logger.warning(f"Could not create learning curve: {e}")
            
            # Metrics summary
            if create_plots.get('metrics_summary', True):
                try:
                    additional_files['metrics_summary'] = model_viz.plot_metrics_summary(metrics)
                except Exception as e:
                    self.logger.warning(f"Could not create metrics summary: {e}")
            
            # Classification report
            if create_plots.get('classification_report', True):
                try:
                    additional_files['classification_report'] = metrics_viz.plot_classification_report(
                        y, y_pred
                    )
                except Exception as e:
                    self.logger.warning(f"Could not create classification report: {e}")
            
            # Prediction distribution
            if create_plots.get('prediction_distribution', True):
                try:
                    additional_files['prediction_distribution'] = metrics_viz.plot_prediction_distribution(
                        y, y_pred
                    )
                except Exception as e:
                    self.logger.warning(f"Could not create prediction distribution: {e}")
            
            # Error analysis
            if create_plots.get('error_analysis', True):
                try:
                    additional_files['error_analysis'] = metrics_viz.plot_error_analysis(
                        y, y_pred, X, list(X.columns)
                    )
                except Exception as e:
                    self.logger.warning(f"Could not create error analysis: {e}")
            
            # Log additional visualizations created
            if additional_files:
                self.logger.info(f"Created {len(additional_files)} additional visualizations:")
                for viz_type, file_path in additional_files.items():
                    self.logger.info(f"  {viz_type}: {file_path}")
            
        except Exception as e:
            self.logger.warning(f"Error creating additional visualizations: {e}")

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the complete ML pipeline with comprehensive visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --config config/pipline.yaml
  python main.py --config config/base.yaml --log-level DEBUG
  python main.py --config config/pipline.yaml --log-file logs/pipeline.log
  python main.py --no-viz  # Run without visualizations
  python main.py --viz-only  # Only create visualizations (requires existing model)
        """
    )
    
    parser.add_argument(
        '--config', 
        type=str, 
        default='config/pipline.yaml',
        help='Path to configuration file (default: config/pipline.yaml)'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level (default: INFO)'
    )
    
    parser.add_argument(
        '--log-file',
        type=str,
        help='Path to log file (optional)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate configuration and data without running pipeline'
    )
    
    parser.add_argument(
        '--no-viz',
        action='store_true',
        help='Disable visualizations (faster execution)'
    )
    
    parser.add_argument(
        '--viz-only',
        action='store_true',
        help='Only create visualizations (requires existing trained model)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Override visualization output directory'
    )
    
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Set up logging
    setup_logging(args.log_level, args.log_file)
    logger = logging.getLogger(__name__)
    
    try:
        # Initialize pipeline
        pipeline = MLPipeline(args.config)
        
        # Override visualization settings if specified
        if args.no_viz:
            pipeline.config['visualization']['enabled'] = False
            logger.info("Visualizations disabled via command line")
        
        if args.output_dir:
            pipeline.config['visualization']['output_dir'] = args.output_dir
            logger.info(f"Visualization output directory overridden: {args.output_dir}")
        
        if args.dry_run:
            logger.info("Dry run mode - validating configuration and data only")
            # Load and validate data without processing
            raw_data = pipeline.load_data()
            logger.info("Dry run completed successfully - configuration and data are valid")
            return
        
        if args.viz_only:
            logger.info("Visualization-only mode - creating visualizations for existing model")
            # This would require loading an existing model and data
            # For now, we'll just run the full pipeline
            logger.warning("Viz-only mode not fully implemented, running full pipeline")
        
        # Run the complete pipeline
        summary = pipeline.run_pipeline()
        
        # Print comprehensive summary
        print("\n" + "="*60)
        print("🎯 ML PIPELINE EXECUTION SUMMARY")
        print("="*60)
        print(f"📊 Status: {summary['pipeline_status'].upper()}")
        print(f"⏱️  Duration: {summary['duration_seconds']:.2f} seconds")
        print(f"📈 Data shape: {summary['data_shape']}")
        print(f"🎨 Visualizations created: {summary['visualizations_created']}")
        
        print("\n📋 Model Performance Metrics:")
        for metric, value in summary['model_metrics'].items():
            print(f"   • {metric.replace('_', ' ').title()}: {value:.4f}")
        
        if summary.get('visualization_files'):
            print(f"\n🎨 Visualization Files Created:")
            for viz_file in summary['visualization_files']:
                print(f"   • {viz_file}")
        
        print(f"\n📁 Results saved in: {pipeline.config['paths']['reports_dir']}")
        print(f"🎨 Visualizations saved in: {pipeline.config['paths'].get('figures_dir', 'reports/figures')}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()