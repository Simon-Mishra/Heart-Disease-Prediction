"""
Shared settings used by all three parts of the project.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"

# Official UCI Heart Disease data (Cleveland Clinic, 303 real patients)
RAW_DATA = DATA_DIR / "processed.cleveland.data"

# The UCI file has no header row - these are the 14 columns in order
COLUMN_NAMES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
                "exang", "oldpeak", "slope", "ca", "thal", "num"]
CLEAN_DATA = DATA_DIR / "heart_clean.csv"      # created by Part 1

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET = "target"

# Continuous features -> scaled with StandardScaler
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Coded categories -> one-hot encoded
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "ca", "thal"]

# Already 0/1 -> used as they are
BINARY_FEATURES = ["sex", "fbs", "exang"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1 = typical angina, 2 = atypical, 3 = non-anginal, 4 = asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = yes, 0 = no)",
    "restecg": "Resting ECG result (0-2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment (1 = up, 2 = flat, 3 = down)",
    "ca": "Number of major vessels coloured by fluoroscopy (0-3)",
    "thal": "Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible defect)",
    "target": "Heart disease (1 = present, 0 = absent)",
}

MODEL_NAMES = ["SVM", "Random Forest", "Logistic Regression"]


def make_dirs():
    for d in (DATA_DIR, OUTPUT_DIR, FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
