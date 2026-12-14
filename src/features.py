"""Temporal feature engineering and label construction.

A sample is one (patient, hour t) decision point using only data up to and
including hour t. The label is 1 when sepsis onset falls in the next
``horizon`` hours, i.e. onset in (t, t + horizon]. Post-onset hours are
excluded entirely so the model can never peek at established sepsis.
"""
from __future__ import annotations

import numpy as np

from .data import VITALS, Cohort

HORIZON = 6          # predict onset within the next 6 hours
MIN_HOUR = 6         # need a baseline + rolling window first
WINDOW = 6           # rolling window length (hours)


def shock_index(series_row: np.ndarray) -> np.ndarray:
    """HR / SBP for a (hours, vitals) trajectory."""
    return series_row[:, VITALS.index("hr")] / np.maximum(
        series_row[:, VITALS.index("sbp")], 1.0)


def _slope(window: np.ndarray) -> np.ndarray:
    """Least-squares slope per hour for each column of (w, v)."""
    w = window.shape[0]
    x = np.arange(w, dtype=float)
    x = x - x.mean()
    denom = float(x @ x)
    return (x @ window) / denom if denom > 0 else np.zeros(window.shape[1])


def patient_features(traj: np.ndarray, t: int, age: float,
                     comorbidity: float) -> np.ndarray:
    """Feature vector at hour t from trajectory (hours, vitals)."""
    window = traj[t - WINDOW + 1: t + 1]              # last 6 hours
    baseline = traj[:WINDOW].mean(axis=0)             # first 6 hours
    current = traj[t]
    rolling_mean = window.mean(axis=0)
    slope = _slope(window)
    variability = window.std(axis=0)
    delta_baseline = current - baseline
    si = shock_index(traj)
    si_window = si[t - WINDOW + 1: t + 1]
    si_feats = np.array([
        si[t], si_window.mean(), si[t] - si[:WINDOW].mean(),
        float(_slope(si_window[:, None])[0]), si_window.std(),
    ])
    static = np.array([age / 100.0, comorbidity])
    return np.concatenate([current, rolling_mean, slope, variability,
                           delta_baseline, si_feats, static])


FEATURE_GROUPS = ["current", "rolling_mean_6h", "slope_6h_per_h",
                  "std_6h", "delta_from_baseline"]


def feature_names() -> list[str]:
    names: list[str] = []
    for group in FEATURE_GROUPS:
        names.extend(f"{group}:{v}" for v in VITALS)
    names.extend(["shock_index", "shock_index_mean_6h",
                  "shock_index_delta_baseline", "shock_index_slope_6h",
                  "shock_index_std_6h", "age_scaled", "comorbidity_count"])
    return names


def _patient_block(traj: np.ndarray, age: float,
                   comorbidity: float) -> np.ndarray:
    """Vectorised features for every hour t >= MIN_HOUR of one patient.

    Row i corresponds to hour t = MIN_HOUR + i and matches
    ``patient_features(traj, t, age, comorbidity)``.
    """
    windows = np.lib.stride_tricks.sliding_window_view(
        traj, WINDOW, axis=0)                    # (T-W+1, vitals, W)
    windows = windows[MIN_HOUR - WINDOW + 1:]    # t = MIN_HOUR ..
    hours = np.arange(MIN_HOUR, traj.shape[0])
    current = traj[hours]
    rolling_mean = windows.mean(axis=2)
    x = np.arange(WINDOW, dtype=float)
    x = x - x.mean()
    slope = np.tensordot(windows, x, axes=([2], [0])) / float(x @ x)
    variability = windows.std(axis=2)
    baseline = traj[:WINDOW].mean(axis=0)
    delta = current - baseline
    si = shock_index(traj)
    si_windows = np.lib.stride_tricks.sliding_window_view(si, WINDOW)
    si_windows = si_windows[MIN_HOUR - WINDOW + 1:]
    si_feats = np.column_stack([
        si[hours], si_windows.mean(axis=1),
        si[hours] - si[:WINDOW].mean(),
        si_windows @ x / float(x @ x), si_windows.std(axis=1),
    ])
    static = np.tile([age / 100.0, comorbidity], (len(hours), 1))
    return np.hstack([current, rolling_mean, slope, variability, delta,
                      si_feats, static])


def build_dataset(cohort: Cohort, patient_idx: np.ndarray,
                  horizon: int = HORIZON, min_hour: int = MIN_HOUR):
    """Return X, y, meta(patient_row, hour, onset) for the given patients."""
    if min_hour != MIN_HOUR:
        raise ValueError(f"min_hour must equal MIN_HOUR={MIN_HOUR}")
    blocks, labels, meta = [], [], []
    for p in patient_idx:
        onset = int(cohort.onset[p])
        last_t = cohort.hours - 1 if onset < 0 else onset - 1
        block = _patient_block(cohort.series[p], cohort.age[p],
                               cohort.comorbidity[p])
        keep = last_t - min_hour + 1
        if keep <= 0:
            continue
        t_values = np.arange(min_hour, last_t + 1)
        blocks.append(block[:keep])
        labels.append(((onset - t_values > 0)
                       & (onset - t_values <= horizon)).astype(int))
        meta.append(np.column_stack([np.full(keep, int(p)), t_values,
                                     np.full(keep, onset)]))
    return (np.vstack(blocks), np.concatenate(labels),
            np.vstack(meta).astype(int))
