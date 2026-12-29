"""
PART 2 - Shreya
Machine Learning Model Implementation: SVM, Random Forest, Logistic Regression

Input : data/heart_clean.csv  (from Part 1)
Output: trained models in outputs/models/, metrics + predictions in outputs/
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from common import (CLEAN_DATA, OUTPUT_DIR, MODEL_DIR, TARGET, FEATURES,
                    NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES,
                    RANDOM_STATE, TEST_SIZE, make_dirs)


def build_preprocessor():
    """Scale numeric columns, one-hot encode categorical columns, keep binary columns."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
    ])


def build_models():
    """Each model is a pipeline: preprocessing -> classifier, with a small grid of settings."""
    return {
        "SVM": (
            Pipeline([("prep", build_preprocessor()),
                      # Calibration lets SVM give a probability (needed for ROC + UI)
                      ("clf", CalibratedClassifierCV(SVC(random_state=RANDOM_STATE),
                                                     ensemble=False, cv=5))]),
            {"clf__estimator__kernel": ["linear", "rbf"],
             "clf__estimator__C": [0.1, 1, 10],
             "clf__estimator__gamma": ["scale", 0.01, 0.1]},
        ),
        "Random Forest": (
            Pipeline([("prep", build_preprocessor()),
                      ("clf", RandomForestClassifier(random_state=RANDOM_STATE))]),
            {"clf__n_estimators": [100, 300],
             "clf__max_depth": [None, 5, 10],
             "clf__min_samples_leaf": [1, 3]},
        ),
        "Logistic Regression": (
            Pipeline([("prep", build_preprocessor()),
                      ("clf", LogisticRegression(max_iter=1000))]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
    }


def main():
    make_dirs()
    if not CLEAN_DATA.exists():
        sys.exit("Clean dataset not found. Run part1_preprocessing.py first.")

    df = pd.read_csv(CLEAN_DATA)
    X, y = df[FEATURES], df[TARGET]

    # ---------- Train / test split (80 / 20, same class ratio in both) ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print("=" * 60)
    print("TRAIN / TEST SPLIT")
    print("=" * 60)
    print(f"Training samples: {len(X_train)}   Testing samples: {len(X_test)}")

    X_test.assign(**{TARGET: y_test.values}).to_csv(OUTPUT_DIR / "test_set.csv", index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, predictions = {}, {"y_true": y_test.tolist()}

    for name, (pipeline, grid) in build_models().items():
        print("\n" + "=" * 60)
        print(f"TRAINING: {name}")
        print("=" * 60)

        # Hyperparameter tuning with 5-fold cross-validation on the TRAINING set only
        search = GridSearchCV(pipeline, grid, cv=cv, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        print(f"Best parameters: {search.best_params_}")
        print(f"Mean CV F1 on training data: {search.best_score_:.4f}")

        # Predictions on unseen test data
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "cv_f1_train": search.best_score_,
            "best_params": {k.replace("clf__estimator__", "").replace("clf__", ""): v for k, v in search.best_params_.items()},
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        results[name] = metrics
        predictions[name] = {"y_pred": y_pred.tolist(), "y_prob": np.round(y_prob, 6).tolist()}

        print(f"Accuracy : {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall   : {metrics['recall']:.4f}")
        print(f"F1-score : {metrics['f1_score']:.4f}")
        print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
        print("Confusion matrix [[TN, FP], [FN, TP]]:")
        print(np.array(metrics["confusion_matrix"]))
        print("\nClassification report:")
        print(classification_report(y_test, y_pred,
                                    target_names=["No disease", "Disease"]))

        file_name = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, MODEL_DIR / file_name)

    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    with open(OUTPUT_DIR / "predictions.json", "w") as f:
        json.dump(predictions, f)

    print(f"\nModels saved in: {MODEL_DIR}")
    print(f"Results saved to: {OUTPUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
