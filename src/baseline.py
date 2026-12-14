"""NEWS2-style rule-based early-warning score (baseline).

A simplified aggregate score in the spirit of NEWS2 using the five
physiological parameters available in the synthetic data (respiratory rate,
SpO2, systolic BP, pulse, temperature). Consciousness and supplemental
oxygen are not simulated, so this is explicitly "NEWS2-style", not NEWS2.
It uses only the current hour - no trend information - which is exactly the
limitation the temporal model is meant to overcome.
"""
from __future__ import annotations

import numpy as np

from .data import VITALS


def _band(values: np.ndarray, edges_scores: list[tuple[float, int]]) -> np.ndarray:
    """Score by ascending upper edges; last entry is the catch-all."""
    out = np.full(values.shape, edges_scores[-1][1], dtype=float)
    for edge, score in reversed(edges_scores[:-1]):
        out = np.where(values <= edge, float(score), out)
    return out


def news2_style_score(traj_or_rows: np.ndarray) -> np.ndarray:
    """Score rows of vitals (..., n_vitals) -> (...) aggregate score 0..15."""
    x = np.asarray(traj_or_rows, dtype=float)
    idx = {v: VITALS.index(v) for v in VITALS}
    rr = _band(x[..., idx["rr"]], [(8, 3), (11, 1), (20, 0), (24, 2), (np.inf, 3)])
    spo2 = _band(x[..., idx["spo2"]], [(91, 3), (93, 2), (95, 1), (np.inf, 0)])
    sbp = _band(x[..., idx["sbp"]],
                [(90, 3), (100, 2), (110, 1), (219, 0), (np.inf, 3)])
    hr = _band(x[..., idx["hr"]],
               [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2), (np.inf, 3)])
    temp = _band(x[..., idx["temp"]],
                 [(35.0, 3), (36.0, 1), (38.0, 0), (39.0, 1), (np.inf, 2)])
    return rr + spo2 + sbp + hr + temp


def scores_for_samples(cohort, meta: np.ndarray) -> np.ndarray:
    """NEWS2-style score at each (patient, hour) sample in meta."""
    rows = cohort.series[meta[:, 0], meta[:, 1]]
    return news2_style_score(rows)
