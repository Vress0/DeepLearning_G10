
# ============================================================
# Name That LLM - TF-IDF + Logistic Regression Baseline
# Validation: StratifiedGroupKFold by prompt_id
# Metric: Balanced Accuracy
# ============================================================

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------

# 自動尋找 Kaggle 輸入資料夾中的 train.csv
train_files = glob.glob("/kaggle/input/**/train.csv", recursive=True)

if not train_files:
    raise FileNotFoundError(
        "找不到 train.csv，請確認已將 Name That LLM 資料集加入 Notebook。"
    )

TRAIN_PATH = train_files[0]
train = pd.read_csv(TRAIN_PATH)

print("Training data:", TRAIN_PATH)
print("Dataset shape:", train.shape)
print("\nColumns:", train.columns.tolist())
print("\nMissing values:")
print(train.isnull().sum())

# 確認必要欄位
required_columns = {"id", "prompt_id", "text", "model"}
assert required_columns.issubset(train.columns), \
    f"缺少必要欄位：{required_columns - set(train.columns)}"

# 基本前處理
train = train.dropna(subset=["prompt_id", "text", "model"]).copy()
train["text"] = train["text"].astype(str)

X = train["text"]
y = train["model"]
groups = train["prompt_id"]

print("\nNumber of samples:", len(train))
print("Number of models:", y.nunique())
print("Number of prompts:", groups.nunique())

print("\nClass distribution:")
print(y.value_counts())

# ------------------------------------------------------------
# 2. Build TF-IDF + Logistic Regression
# ------------------------------------------------------------

# Word-level TF-IDF
word_tfidf = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    max_features=150000,
    sublinear_tf=True,
    strip_accents="unicode",
    dtype=np.float32
)

# Character-level TF-IDF
char_tfidf = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=200000,
    sublinear_tf=True,
    dtype=np.float32
)

# Combine two feature extractors
features = FeatureUnion([
    ("word", word_tfidf),
    ("char", char_tfidf)
])

# Complete pipeline
model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        C=4.0,
        solver="lbfgs",
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ))
])

# ------------------------------------------------------------
# 3. Grouped Cross Validation
# ------------------------------------------------------------

# 5-fold CV, keeping the same prompt_id in one fold
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_predictions = np.empty(len(train), dtype=object)
fold_scores = []

for fold, (train_idx, valid_idx) in enumerate(
    cv.split(X, y, groups=groups), start=1
):
    print(f"\n========== Fold {fold} ==========")

    X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
    y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

    # Check prompt leakage
    train_prompts = set(groups.iloc[train_idx])
    valid_prompts = set(groups.iloc[valid_idx])
    assert train_prompts.isdisjoint(valid_prompts)

    print("Train samples:", len(train_idx))
    print("Valid samples:", len(valid_idx))
    print("Train prompts:", len(train_prompts))
    print("Valid prompts:", len(valid_prompts))

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_valid)
    oof_predictions[valid_idx] = predictions

    # Evaluate
    fold_acc = accuracy_score(y_valid, predictions)
    fold_bal_acc = balanced_accuracy_score(y_valid, predictions)

    fold_scores.append(fold_bal_acc)

    print(f"Accuracy:          {fold_acc:.4f}")
    print(f"Balanced Accuracy: {fold_bal_acc:.4f}")

# ------------------------------------------------------------
# 4. Overall Evaluation
# ------------------------------------------------------------

overall_acc = accuracy_score(y, oof_predictions)
overall_bal_acc = balanced_accuracy_score(y, oof_predictions)

print("\n========== Overall Results ==========")
print(f"Overall Accuracy:          {overall_acc:.4f}")
print(f"Overall Balanced Accuracy: {overall_bal_acc:.4f}")
print(f"Mean Fold Balanced Acc:    {np.mean(fold_scores):.4f}")
print(f"Std Fold Balanced Acc:     {np.std(fold_scores):.4f}")

print("\nClassification Report:")
print(classification_report(y, oof_predictions, zero_division=0))

# ------------------------------------------------------------
# 5. Confusion Matrix
# ------------------------------------------------------------

labels = sorted(y.unique())

cm = confusion_matrix(
    y,
    oof_predictions,
    labels=labels
)

plt.figure(figsize=(14, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("TF-IDF + Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Model")
plt.ylabel("Actual Model")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. Save validation results
# ------------------------------------------------------------

validation_results = pd.DataFrame({
    "id": train["id"],
    "prompt_id": train["prompt_id"],
    "true_model": y,
    "predicted_model": oof_predictions
})

validation_results.to_csv(
    "baseline_oof_predictions.csv",
    index=False
)

print("\nSaved: baseline_oof_predictions.csv")
