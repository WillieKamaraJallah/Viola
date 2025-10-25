"""
constants and enumerations.
"""

from enum import Enum

# Path constants
RAW_DATA_PATH = 'data/raw/data.csv'#Add data file path here
PROCESSED_DATA_PATH = 'data/processed/cleaned_data.csv' #Add the data cleaning path from the processed data file here.
MODELS_DIR = 'models/'
REPORTS_DIR = 'reports/'
FIGURES_DIR = 'reports/figures/'

# Data constants
TARGET_COLUMN = 'target'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Preprocessing constants
NUMERICAL_IMPUTER_STRATEGY = 'median'
CATEGORICAL_IMPUTER_STRATEGY = 'most_frequent'
SCALER_TYPE = 'standard'  # 'standard', 'minmax', 'robust'

# Model constants
DEFAULT_MODEL_PARAMS = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': None,
        'random_state': RANDOM_STATE
    },
    'logistic_regression': {
        'C': 1.0,
        'penalty': 'l2',
        'random_state': RANDOM_STATE
    }
}

class ModelType(Enum):
    """Supported model types."""
    RANDOM_FOREST = 'random_forest'
    LOGISTIC_REGRESSION = 'logistic_regression'
    XGBOOST = 'xgboost'
    SVM = 'svm'

class MetricType(Enum):
    """Supported evaluation metrics."""
    ACCURACY = 'accuracy'
    PRECISION = 'precision'
    RECALL = 'recall'
    F1 = 'f1'
    ROC_AUC = 'roc_auc'