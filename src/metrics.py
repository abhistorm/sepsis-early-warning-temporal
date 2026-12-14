"""Evaluation metrics implemented from scratch with NumPy."""
from __future__ import annotations

import numpy as np


def _check(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y and s must be 1-D arrays of equal length")
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("need both classes present")
    return y, s


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic (ties averaged)."""
    y, s = _check(y, s)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # average rank, 1-based
        i = j + 1
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under precision-recall curve (step / average-precision style)."""
    y, s = _check(y, s)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / y.sum()
    # AP: sum over positive steps of precision * delta_recall
    return float(np.sum(precision[y_sorted == 1]) / y.sum()
                 ) if recall[-1] == 1.0 else float(
                     np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def roc_curve(y: np.ndarray, s: np.ndarray):
    y, s = _check(y, s)
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # Keep only the last point of each distinct score (threshold = score).
    distinct = np.concatenate([s_sorted[:-1] != s_sorted[1:], [True]])
    tpr = np.concatenate([[0.0], tp[distinct] / (y == 1).sum()])
    fpr = np.concatenate([[0.0], fp[distinct] / (y == 0).sum()])
    thresholds = np.concatenate([[np.inf], s_sorted[distinct]])
    return fpr, tpr, thresholds


def pr_curve(y: np.ndarray, s: np.ndarray):
    y, s = _check(y, s)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / y.sum()
    return recall, precision


def confusion_at(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(s, dtype=float) >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "ppv": tp / (tp + fp) if tp + fp else 0.0,
        "npv": tn / (tn + fn) if tn + fn else 0.0,
        "alert_rate": float(pred.mean()),
    }


def threshold_for_specificity(y: np.ndarray, s: np.ndarray,
                              target_specificity: float = 0.90) -> float:
    """Smallest threshold whose specificity is >= target (on given data)."""
    y, s = _check(y, s)
    neg = np.sort(s[y == 0])
    candidates = np.unique(s)  # ascending; smallest valid = most sensitive
    fp = len(neg) - np.searchsorted(neg, candidates, side="left")
    specificity = 1.0 - fp / len(neg)
    valid = candidates[specificity >= target_specificity]
    if len(valid) == 0:
        return float(np.nextafter(candidates[-1], np.inf))
    return float(valid[0])


def sensitivity_at_specificity(y: np.ndarray, s: np.ndarray,
                               target_specificity: float = 0.90) -> float:
    """Sensitivity read off the ROC curve at exactly the target specificity
    (linear interpolation between ROC points; descriptive, same-data)."""
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(1.0 - target_specificity, fpr, tpr))


def calibration_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Mean predicted vs observed rate in equal-width probability bins."""
    y = np.asarray(y).astype(float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    rows = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
        if mask.sum() == 0:
            continue
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                     "mean_predicted": float(p[mask].mean()),
                     "observed_rate": float(y[mask].mean())})
    return rows


def lead_times(meta: np.ndarray, scores: np.ndarray,
               threshold: float) -> dict:
    """Per-patient first sustained-alert lead time (onset - alert hour).

    A sustained alert needs the score at/above threshold for two
    consecutive hourly samples, so one spurious spike does not count as
    an early warning. Only sepsis patients, only alerts strictly before
    onset count.
    """
    leads, detected, total = [], 0, 0
    patients = np.unique(meta[meta[:, 2] >= 0, 0])
    for p in patients:
        rows = np.where(meta[:, 0] == p)[0]
        onset = int(meta[rows[0], 2])
        total += 1
        hours_row = meta[rows, 1]
        alert = scores[rows] >= threshold
        sustained = alert[:-1] & alert[1:] & (np.diff(hours_row) == 1)
        alert_hours = hours_row[:-1][sustained]
        alert_hours = alert_hours[alert_hours < onset]
        if len(alert_hours):
            detected += 1
            leads.append(onset - int(alert_hours.min()))
    leads_arr = np.array(leads, dtype=float)
    return {
        "sepsis_patients": int(total),
        "detected_before_onset": int(detected),
        "detection_rate": float(detected / total) if total else 0.0,
        "median_lead_hours": float(np.median(leads_arr)) if len(leads_arr) else None,
        "mean_lead_hours": float(leads_arr.mean()) if len(leads_arr) else None,
        "lead_hours_list": leads_arr.tolist(),
    }
