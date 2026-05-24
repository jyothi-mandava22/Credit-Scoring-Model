import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, classification_report,
                              ConfusionMatrixDisplay)
import joblib
import matplotlib.pyplot as plt
import os
from preprocess import load_and_clean, feature_engineer, get_splits

def train_xgb(X_train, y_train):
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=cv, scoring="roc_auc")
    print(f"CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    model.fit(X_train, y_train, verbose=100)
    return model

def evaluate(model, X_test, y_test, output_dir="models/"):
    os.makedirs(output_dir, exist_ok=True)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    auc = roc_auc_score(y_test, y_pred_prob)
    print(f"\nTest AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
    plt.title("Confusion Matrix")
    plt.savefig(f"{output_dir}confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to {output_dir}")

    joblib.dump(model, f"{output_dir}xgb_model.pkl")
    print(f"Model saved to {output_dir}xgb_model.pkl")
    return auc

if __name__ == "__main__":
    print("Loading and preprocessing data...")
    df = load_and_clean("data/raw/cs-training.csv")
    df = feature_engineer(df)

    print("Splitting data and applying SMOTE...")
    X_train, X_test, y_train, y_test = get_splits(df)
    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

    print("\nTraining XGBoost model...")
    model = train_xgb(X_train, y_train)

    print("\nEvaluating model...")
    evaluate(model, X_test, y_test)