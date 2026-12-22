"""
train_model.py
--------------
Trains, compares, evaluates, and saves the Plant Disease Detection ML model.

Models benchmarked via Stratified 5-Fold Cross-Validation:
1. Random Forest Classifier (Bagged Gini Decision Trees)
2. Extra Trees Classifier (Randomized Split Thresholds)
3. Multinomial Softmax Regression (L2-regularized Linear Classifier)
4. Soft-Voting Ensemble (RF + Extra Trees + Softmax Regression)

Saves:
- `model/plant_disease_model.joblib`  (trained model + metadata + evaluation artifacts)
- `model/evaluation_metrics.json`     (human-readable metrics summary)

Run:
    python train_model.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from feature_extractor import get_feature_columns
from generate_data import main as generate_all_data
from ml_models import (
    ExtraTreesModel,
    RandomForestModel,
    SoftVotingEnsembleModel,
    SoftmaxRegressionModel,
    accuracy_score_np,
    classification_metrics_np,
    confusion_matrix_np,
    stratified_kfold_indices,
    stratified_train_test_split,
)


def _make_model(name: str):
    """Factory that returns a fresh untrained model instance for CV or final fit."""
    if name == "Random Forest":
        return RandomForestModel(n_estimators=90, max_depth=12, random_state=42)
    if name == "Extra Trees":
        return ExtraTreesModel(n_estimators=110, max_depth=14, random_state=123)
    if name == "Softmax Regression":
        return SoftmaxRegressionModel(lr=0.25, epochs=500, reg=0.015)
    if name == "Soft-Voting Ensemble":
        return SoftVotingEnsembleModel(
            models=[
                ("rf", RandomForestModel(n_estimators=80, max_depth=12, random_state=42)),
                ("et", ExtraTreesModel(n_estimators=100, max_depth=14, random_state=123)),
                ("lr", SoftmaxRegressionModel(lr=0.25, epochs=500, reg=0.015)),
            ],
            weights=[2.0, 2.0, 1.5],
        )
    raise ValueError(f"Unknown model name: {name}")


def train_and_evaluate(base_dir: Path | None = None) -> Dict[str, Any]:
    """Train and evaluate candidate models, persisting the best performer."""
    root = base_dir or Path(__file__).resolve().parent
    dataset_path = root / "leaf_features_dataset.csv"
    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Auto-generate dataset & sample images if missing
    if not dataset_path.exists():
        print("leaf_features_dataset.csv not found — generating automatically...")
        generate_all_data()

    df = pd.read_csv(dataset_path)
    feature_cols = get_feature_columns()

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y = df["Class_Name"].to_numpy()
    class_names = sorted(np.unique(y).tolist())

    # Stratified 80/20 split preserves exact class balance in train & test sets
    X_train, X_test, y_train, y_test = stratified_train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    cv_splits = stratified_kfold_indices(y_train, n_splits=5, random_state=42)

    model_names = [
        "Random Forest",
        "Extra Trees",
        "Softmax Regression",
        "Soft-Voting Ensemble",
    ]

    comparison_rows = []
    best_name = ""
    best_score = -1.0
    best_model = None
    fitted_rf = None

    print("Benchmarking models (5-fold Stratified CV + hold-out test set):")
    for name in model_names:
        # 5-fold Stratified Cross-Validation on the training split
        fold_accs = []
        for trn_idx, val_idx in cv_splits:
            cv_model = _make_model(name)
            cv_model.fit(X_train[trn_idx], y_train[trn_idx])
            val_preds = cv_model.predict(X_train[val_idx])
            fold_accs.append(accuracy_score_np(y_train[val_idx], val_preds))

        # Fit on full training split and evaluate on hold-out test set
        model = _make_model(name)
        model.fit(X_train, y_train)
        if name == "Random Forest":
            fitted_rf = model

        preds = model.predict(X_test)
        test_acc = accuracy_score_np(y_test, preds)
        test_f1, _ = classification_metrics_np(y_test, preds, class_names)
        cv_mean = float(np.mean(fold_accs))
        cv_std = float(np.std(fold_accs))

        print(
            f"  - {name:22s} | CV Acc: {cv_mean*100:5.2f}% (+/- {cv_std*100:4.2f}%) "
            f"| Test Acc: {test_acc*100:5.2f}% | Macro F1: {test_f1*100:5.2f}%"
        )

        comparison_rows.append({
            "Model": name,
            "CV_Accuracy_Pct": round(cv_mean * 100, 2),
            "CV_Std_Pct": round(cv_std * 100, 2),
            "Test_Accuracy_Pct": round(test_acc * 100, 2),
            "Test_Macro_F1_Pct": round(test_f1 * 100, 2),
        })

        # Select model prioritizing CV accuracy, breaking ties by test macro F1
        combined_score = cv_mean + 0.001 * test_f1
        if combined_score > best_score:
            best_score = combined_score
            best_name = name
            best_model = model

    assert best_model is not None and fitted_rf is not None

    # Final detailed evaluation on the hold-out test set
    y_pred = best_model.predict(X_test)
    best_acc = accuracy_score_np(y_test, y_pred)
    best_f1, report = classification_metrics_np(y_test, y_pred, class_names)
    cm = confusion_matrix_np(y_test, y_pred, class_names)

    importance_pairs = sorted(
        zip(feature_cols, [float(v) for v in fitted_rf.feature_importances_]),
        key=lambda item: item[1],
        reverse=True,
    )

    artifact = {
        "model": best_model,
        "best_model_name": best_name,
        "feature_cols": feature_cols,
        "class_names": class_names,
        "metrics": {
            "best_model_name": best_name,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "total_samples": int(len(df)),
            "num_classes": int(len(class_names)),
            "num_features": int(len(feature_cols)),
            "test_accuracy_pct": round(best_acc * 100, 2),
            "test_macro_f1_pct": round(best_f1 * 100, 2),
            "model_comparison": comparison_rows,
            "confusion_matrix": cm.tolist(),
            "class_names": class_names,
            "feature_importances": [
                {"Feature": feat, "Importance": round(imp, 5)}
                for feat, imp in importance_pairs
            ],
            "classification_report": report,
        },
    }

    model_path = model_dir / "plant_disease_model.joblib"
    metrics_path = model_dir / "evaluation_metrics.json"
    joblib.dump(artifact, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(artifact["metrics"], f, indent=2)

    print(f"\nBest model selected: {best_name} (Test Acc: {best_acc*100:.2f}%, Macro F1: {best_f1*100:.2f}%)")
    print(f"Saved model to   : {model_path}")
    print(f"Saved metrics to : {metrics_path}")
    return artifact


if __name__ == "__main__":
    train_and_evaluate()
