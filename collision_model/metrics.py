"""Evaluation metrics and threshold selection shared by the CNN and the classical baselines.

Positive class (1) = collision imminent = robot should STOP.
  false-proceed rate (FNR) = missed collisions / all collision frames   <- the safety-critical error
  false-stop rate   (FPR) = unnecessary stops / all safe frames
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn import metrics as skm


def binary_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    y = y.astype(int)
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    pos, neg = max(tp + fn, 1), max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / pos
    return {
        "threshold": float(thr),
        "accuracy": (tp + tn) / max(len(y), 1),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_proceed_rate": fn / pos,
        "false_stop_rate": fp / neg,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    return {
        "roc_auc": float(skm.roc_auc_score(y, score)),
        "avg_precision": float(skm.average_precision_score(y, score)),
    }


def select_thresholds(y_val: np.ndarray, s_val: np.ndarray, target_recall: float,
                      default: float = 0.5) -> dict:
    """Pick operating points on the VALIDATION set only.

    default : fixed threshold (0.5 for probabilities, 0 for SVM margins)
    best_f1 : threshold that maximises F1
    safety  : highest threshold whose recall >= target_recall (i.e. at most
              (1 - target_recall) of collisions missed), keeping false stops as low
              as possible under that constraint.
    """
    prec, rec, thr = skm.precision_recall_curve(y_val, s_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_f1 = float(thr[np.argmax(f1)])
    ok = np.where(rec[:-1] >= target_recall)[0]
    safety = float(thr[ok.max()]) if len(ok) else float(thr.min())
    return {"default": default, "best_f1": best_f1, "safety": safety}


def full_report(y_val, s_val, y_test, s_test, target_recall: float = 0.95,
                default_thr: float = 0.5) -> dict:
    thrs = select_thresholds(y_val, s_val, target_recall, default_thr)
    return {
        "target_recall": target_recall,
        "val": ranking_metrics(y_val, s_val),
        "test": ranking_metrics(y_test, s_test),
        "test_at_threshold": {name: binary_metrics(y_test, s_test, t) for name, t in thrs.items()},
        "test_positive_rate": float(np.mean(y_test)),
    }


def print_report(name: str, rep: dict) -> None:
    t = rep["test"]
    print(f"\n=== {name} ===")
    print(f"test ROC-AUC {t['roc_auc']:.4f} | AP {t['avg_precision']:.4f} | "
          f"positives {rep['test_positive_rate']:.1%}")
    print(f"{'operating point':<10} {'thr':>8} {'acc':>7} {'prec':>7} {'recall':>7} "
          f"{'F1':>7} {'false-proceed':>14} {'false-stop':>11}")
    print("(thr is a probability for the CNN, a decision-function value for classical models)")
    for k, m in rep["test_at_threshold"].items():
        print(f"{k:<10} {m.get('threshold_prob', m['threshold']):>8.3f} {m['accuracy']:>7.3f} {m['precision']:>7.3f} "
              f"{m['recall']:>7.3f} {m['f1']:>7.3f} {m['false_proceed_rate']:>14.3f} "
              f"{m['false_stop_rate']:>11.3f}")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
