"""Learn a class correction from external margins on official training rows only."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def corrected_log_scores(train_margins, train_labels, margins, label_order):
    label_order = list(label_order)
    if len(set(label_order)) != len(label_order) or set(train_labels) != set(label_order):
        raise ValueError("Missing or duplicate classes")
    if train_margins.shape != (len(train_labels), len(label_order)) or margins.shape[1] != len(label_order):
        raise ValueError("Expected one margin per class")
    scaler = StandardScaler().fit(train_margins)
    model = LogisticRegression(C=0.1, max_iter=500)
    model.fit(scaler.transform(train_margins).clip(-5, 5), train_labels)
    p = model.predict_proba(scaler.transform(margins).clip(-5, 5))
    cols = [list(model.classes_).index(label) for label in label_order]
    return np.log(p[:, cols].clip(0.001, 1))
