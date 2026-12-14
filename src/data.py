"""Synthetic ICU time-series generation.

Every record here is simulated from hand-written generative rules. No real
patient data is used anywhere in this project. Sepsis patients deteriorate
gradually over roughly the 12 hours before a labelled onset hour; controls
stay near their personal baseline, although some controls experience a
transient non-septic perturbation (pain / fever / agitation style bump) so a
purely instantaneous score produces false alarms that a temporal model can
learn to discount.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VITALS = ["hr", "sbp", "map", "temp", "rr", "spo2", "lactate", "wbc"]
VITAL_UNITS = {
    "hr": "bpm", "sbp": "mmHg", "map": "mmHg", "temp": "degC",
    "rr": "breaths/min", "spo2": "%", "lactate": "mmol/L", "wbc": "10^9/L",
}
# Population centre / between-patient SD / within-patient hourly noise SD.
_CENTRE = np.array([78.0, 122.0, 86.0, 36.9, 16.0, 97.5, 1.1, 7.5])
_BETWEEN_SD = np.array([9.0, 14.0, 9.0, 0.35, 2.2, 1.2, 0.35, 1.8])
_NOISE_SD = np.array([5.0, 7.0, 5.0, 0.22, 1.7, 0.85, 0.28, 0.95])
# Full deterioration shift reached at onset (before per-patient scaling).
_SEPSIS_SHIFT = np.array([21.0, -21.0, -15.0, 1.35, 8.0, -4.6, 2.0, 5.0])
# Transient non-septic bump: raised HR/temp/RR but preserved BP and lactate.
_BUMP_SHIFT = np.array([18.0, 6.0, 4.0, 1.1, 5.0, -1.2, 0.25, 1.2])
_CLIP_LO = np.array([35.0, 55.0, 35.0, 34.0, 6.0, 78.0, 0.3, 1.5])
_CLIP_HI = np.array([175.0, 210.0, 150.0, 41.0, 42.0, 100.0, 9.0, 32.0])


@dataclass
class Cohort:
    """A synthetic cohort: series[p, t, v], onset[p] = hour or -1."""

    series: np.ndarray          # (n_patients, hours, n_vitals) float64
    onset: np.ndarray           # (n_patients,) int, -1 for controls
    age: np.ndarray             # (n_patients,) years
    comorbidity: np.ndarray     # (n_patients,) count 0..4
    hours: int

    @property
    def n_patients(self) -> int:
        return int(self.series.shape[0])

    @property
    def is_sepsis(self) -> np.ndarray:
        return self.onset >= 0


def _ar1_noise(rng: np.random.Generator, hours: int, sd: np.ndarray,
               rho: float = 0.55) -> np.ndarray:
    """Correlated hourly noise, shape (hours, n_vitals)."""
    eps = rng.normal(0.0, 1.0, size=(hours, len(sd)))
    out = np.empty_like(eps)
    state = np.zeros(len(sd))
    scale = np.sqrt(1.0 - rho ** 2)
    for t in range(hours):
        state = rho * state + scale * eps[t]
        out[t] = state * sd
    return out


def _ramp(hours: int, onset: int, lead: float = 12.0) -> np.ndarray:
    """Smooth 0->1 deterioration ramp ending (near 1) at onset."""
    t = np.arange(hours, dtype=float)
    # Logistic centred 5h before onset: small at onset-12, ~0.92 at onset.
    return 1.0 / (1.0 + np.exp(-(t - (onset - 5.0)) / (lead / 5.0)))


def generate_cohort(n_patients: int = 1500, hours: int = 48,
                    sepsis_fraction: float = 0.30,
                    seed: int = 20261214) -> Cohort:
    """Generate a deterministic synthetic cohort."""
    if n_patients < 10:
        raise ValueError("n_patients must be >= 10")
    if hours < 24:
        raise ValueError("hours must be >= 24")
    if not 0.0 < sepsis_fraction < 1.0:
        raise ValueError("sepsis_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    series = np.empty((n_patients, hours, len(VITALS)))
    onset = np.full(n_patients, -1, dtype=int)
    age = np.clip(rng.normal(62.0, 16.0, n_patients), 18, 95)
    comorbidity = rng.integers(0, 5, n_patients)
    n_sepsis = int(round(n_patients * sepsis_fraction))
    sepsis_idx = rng.permutation(n_patients)[:n_sepsis]
    is_sepsis = np.zeros(n_patients, dtype=bool)
    is_sepsis[sepsis_idx] = True

    for p in range(n_patients):
        baseline = _CENTRE + rng.normal(0.0, _BETWEEN_SD)
        # Older / more comorbid patients sit slightly worse at baseline.
        baseline[0] += 0.06 * (age[p] - 62.0)
        baseline[6] += 0.07 * comorbidity[p]
        circadian = np.outer(np.sin(2 * np.pi * np.arange(hours) / 24.0),
                             np.array([2.0, 3.0, 2.0, 0.12, 0.4, 0.0, 0.0, 0.0]))
        traj = baseline + circadian + _ar1_noise(rng, hours, _NOISE_SD)
        if is_sepsis[p]:
            onset[p] = int(rng.integers(20, hours - 4))  # 20..43
            strength = float(np.clip(rng.normal(1.0, 0.45), 0.25, 1.6))
            # Each vital responds by a different amount in each patient;
            # some barely move, which keeps the task from being trivial.
            per_vital = np.clip(rng.normal(1.0, 0.45, len(VITALS)), 0.1, 1.8)
            shift = _SEPSIS_SHIFT * strength * per_vital
            # ~15% hypothermic presentation instead of fever.
            if rng.random() < 0.15:
                shift[3] = -abs(shift[3]) * 0.7
            traj = traj + np.outer(_ramp(hours, onset[p]), shift)
            # Variability grows as the patient deteriorates.
            traj = traj + _ar1_noise(rng, hours, _NOISE_SD * 0.7) \
                * _ramp(hours, onset[p])[:, None]
        elif rng.random() < 0.16:
            # Hard-negative controls: a sustained partial deterioration
            # (e.g. non-septic inflammation) that never becomes sepsis.
            pseudo_onset = int(rng.integers(22, hours - 2))
            partial = _SEPSIS_SHIFT * rng.uniform(0.3, 0.62) \
                * np.clip(rng.normal(1.0, 0.4, len(VITALS)), 0.1, 1.6)
            partial[6] *= 0.35   # lactate stays comparatively preserved
            partial[7] *= 0.5
            traj = traj + np.outer(_ramp(hours, pseudo_onset), partial)
        elif rng.random() < 0.34:
            # Transient non-septic perturbation in some controls.
            start = int(rng.integers(8, hours - 10))
            width = float(rng.uniform(2.0, 4.5))
            t = np.arange(hours, dtype=float)
            bump = np.exp(-0.5 * ((t - start) / width) ** 2)
            traj = traj + np.outer(bump, _BUMP_SHIFT * rng.uniform(0.6, 1.35))
        series[p] = np.clip(traj, _CLIP_LO, _CLIP_HI)
    return Cohort(series=series, onset=onset, age=age,
                  comorbidity=comorbidity.astype(float), hours=hours)


def split_by_patient(cohort: Cohort, seed: int = 7,
                     fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified (sepsis/control) patient-level train/val/test indices."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    parts: list[list[int]] = [[], [], []]
    for group in (np.where(cohort.is_sepsis)[0], np.where(~cohort.is_sepsis)[0]):
        shuffled = rng.permutation(group)
        n = len(shuffled)
        cuts = [int(round(fractions[0] * n)),
                int(round((fractions[0] + fractions[1]) * n))]
        for i, chunk in enumerate(np.split(shuffled, cuts)):
            parts[i].extend(chunk.tolist())
    return tuple(np.array(sorted(p), dtype=int) for p in parts)  # type: ignore[return-value]
