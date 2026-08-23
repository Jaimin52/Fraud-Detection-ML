import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

def evaluate_probabilities(y_true, probs, threshold=0.5):
    y, p = np.asarray(y_true), np.asarray(probs)
    preds = (p >= threshold).astype(int)
    
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    
    # Calculate F2 Score: Weights Recall twice as much as Precision
    # Formula: (1 + 2^2) * (prec * rec) / ((2^2 * prec) + rec)
    f2 = (5 * prec * rec) / ((4 * prec) + rec) if (prec + rec) > 0 else 0.0
    
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1_score(y, preds, zero_division=0),
        "f2": f2,
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p)
    }

def print_metrics(logger, label, metrics, prefix="   "):
    parts = [
        f"precision={metrics['precision']:.4f}", 
        f"recall={metrics['recall']:.4f}", 
        f"f1={metrics['f1']:.4f}",
        f"f2={metrics.get('f2', 0.0):.4f}"  # Added F2 to console output
    ]
    if "pr_auc" in metrics: 
        parts.append(f"PR-AUC={metrics['pr_auc']:.4f}")
    if "roc_auc" in metrics: 
        parts.append(f"ROC-AUC={metrics['roc_auc']:.4f}")
        
    logger.info(f"{prefix}{label}:  " + "  ".join(parts))

def find_best_f1_threshold(y_true, probs):
    """
    NOTE: Despite the name (kept for backward compatibility with modeling.py), 
    this now optimizes for the F2-score. F2 weights Recall twice as heavily 
    as Precision, which is the industry standard for fraud detection.
    """
    y, p = np.asarray(y_true), np.asarray(probs)
    thresholds = np.arange(0.001, 0.991, 0.005)
    
    # Initialize with default 0.5 threshold
    best_t, best_m = 0.5, evaluate_probabilities(y, p, 0.5)
    
    for t in thresholds:
        m = evaluate_probabilities(y, p, t)
        # Optimize for F2, with Recall as a tie-breaker
        if m["f2"] > best_m["f2"] + 1e-6 or (abs(m["f2"] - best_m["f2"]) <= 1e-6 and m["recall"] > best_m["recall"]):
            best_t, best_m = float(t), m
            
    return best_t, best_m

def select_validation_operating_points(y, p, targets):
    pr, re, th = precision_recall_curve(y, p)
    rows = []
    for tgt in targets:
        valid = np.where(re[:-1] >= tgt)[0]
        if len(valid) == 0: 
            rows.append({
                "target_recall": tgt, 
                "validation_precision": np.nan, 
                "validation_recall": np.nan, 
                "threshold": np.nan
            })
        else:
            idx = int(valid[-1])
            rows.append({
                "target_recall": tgt, 
                "validation_precision": float(pr[idx]), 
                "validation_recall": float(re[idx]), 
                "threshold": float(th[idx])
            })
    return pd.DataFrame(rows)

def evaluate_frozen_operating_points(y, p, v_ops):
    rows = []
    for _, row in v_ops.dropna(subset=["threshold"]).iterrows():
        m = evaluate_probabilities(y, p, float(row["threshold"]))
        rows.append({
            "target_recall": float(row["target_recall"]), 
            "threshold": row["threshold"], 
            "test_precision": m["precision"], 
            "test_recall": m["recall"], 
            "test_f1": m["f1"],
            "test_f2": m.get("f2", 0.0)
        })
    return pd.DataFrame(rows)

def save_pr_curve(y, p, title, path):
    pr, re, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    plt.figure(figsize=(8, 6))
    plt.plot(re, pr, label=f"PR-AUC = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()