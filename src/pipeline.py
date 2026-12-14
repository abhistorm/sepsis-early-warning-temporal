"""End-to-end experiment: generate -> split by patient -> features ->
train MLP -> compare with NEWS2-style baseline -> metrics + plots.

All data is synthetic. Thresholds are chosen on the VALIDATION split
(targeting 90% specificity) and only then applied to the test split, so
test sensitivity / specificity / lead time are honest out-of-sample numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .baseline import scores_for_samples
from .data import VITALS, generate_cohort, split_by_patient
from .features import HORIZON, build_dataset, feature_names
from .metrics import (calibration_table, confusion_at, lead_times, pr_auc,
                      pr_curve, roc_auc, roc_curve,
                      sensitivity_at_specificity, threshold_for_specificity)
from .model import MLPClassifier, PlattCalibrator, Standardizer

ROOT = Path(__file__).resolve().parent.parent


def _evaluate(y_test, scores_test, y_val, scores_val, meta_test) -> dict:
    threshold = threshold_for_specificity(y_val, scores_val, 0.90)
    conf = confusion_at(y_test, scores_test, threshold)
    leads = lead_times(meta_test, scores_test, threshold)
    return {
        "roc_auc": roc_auc(y_test, scores_test),
        "pr_auc": pr_auc(y_test, scores_test),
        "sensitivity_at_90pct_specificity_test_roc": sensitivity_at_specificity(
            y_test, scores_test, 0.90),
        "threshold_from_validation_at_90pct_specificity": threshold,
        "test_at_threshold": conf,
        "lead_time": {k: v for k, v in leads.items()
                      if k != "lead_hours_list"},
        "_leads": leads["lead_hours_list"],
    }


def _plot_trajectories(cohort, path: Path) -> None:
    rng = np.random.default_rng(3)
    sepsis = rng.choice(np.where(cohort.is_sepsis)[0], 14, replace=False)
    controls = rng.choice(np.where(~cohort.is_sepsis)[0], 14, replace=False)
    panels = [("hr", "Heart rate (bpm)"), ("map", "MAP (mmHg)"),
              ("temp", "Temperature (degC)"), ("lactate", "Lactate (mmol/L)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (vital, label) in zip(axes.ravel(), panels):
        vi = VITALS.index(vital)
        for p in controls:
            ax.plot(cohort.series[p, :, vi], color="#7aa6c2", alpha=0.45, lw=1)
        for p in sepsis:
            onset = int(cohort.onset[p])
            rel = np.arange(cohort.hours) - onset
            ax.plot(rel, cohort.series[p, :, vi], color="#c0392b", alpha=0.5, lw=1)
        ax.axvline(0, color="black", ls="--", lw=1)
        ax.axvspan(-HORIZON, 0, color="orange", alpha=0.12)
        ax.set_ylabel(label); ax.grid(alpha=0.3)
    axes[0, 0].plot([], [], color="#c0392b", label="sepsis (aligned to onset)")
    axes[0, 0].plot([], [], color="#7aa6c2", label="control (clock hour)")
    axes[0, 0].legend(fontsize=8, loc="best")
    for ax in axes[1]:
        ax.set_xlabel("Hours relative to sepsis onset (controls: clock hour)")
    fig.suptitle("Synthetic ICU trajectories: sepsis vs control\n"
                 "orange band = 6h prediction horizon", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


def _plot_curves(y, p_model, p_base, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for scores, label, colour in (
            (p_model, f"Temporal MLP (AUC {roc_auc(y, p_model):.3f})", "#1a7f4b"),
            (p_base, f"NEWS2-style (AUC {roc_auc(y, p_base):.3f})", "#c0392b")):
        fpr, tpr, _ = roc_curve(y, scores)
        axes[0].plot(fpr, tpr, label=label, color=colour, lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("Sensitivity")
    axes[0].set_title("ROC curve (test, synthetic)"); axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    for scores, label, colour in (
            (p_model, f"Temporal MLP (PR-AUC {pr_auc(y, p_model):.3f})", "#1a7f4b"),
            (p_base, f"NEWS2-style (PR-AUC {pr_auc(y, p_base):.3f})", "#c0392b")):
        recall, precision = pr_curve(y, scores)
        axes[1].plot(recall, precision, label=label, color=colour, lw=2)
    axes[1].axhline(y.mean(), color="k", ls="--", lw=1,
                    label=f"prevalence {y.mean():.3f}")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve (test, synthetic)")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_lead_and_tradeoff(y, p_model, p_base, leads_model, leads_base,
                            path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    bins = np.arange(0.5, 16.5, 1.0)
    axes[0].hist(leads_model, bins=bins, alpha=0.75, color="#1a7f4b",
                 label=f"Temporal MLP (n={len(leads_model)})")
    axes[0].hist(leads_base, bins=bins, alpha=0.6, color="#c0392b",
                 label=f"NEWS2-style (n={len(leads_base)})")
    if len(leads_model):
        axes[0].axvline(np.median(leads_model), color="#1a7f4b", ls="--")
    if len(leads_base):
        axes[0].axvline(np.median(leads_base), color="#c0392b", ls="--")
    axes[0].set_xlabel("First-alert lead time before onset (hours)")
    axes[0].set_ylabel("Sepsis patients")
    axes[0].set_title("Early-warning lead time (validation threshold)")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=9)
    for scores, label, colour in ((p_model, "Temporal MLP", "#1a7f4b"),
                                  (p_base, "NEWS2-style", "#c0392b")):
        fpr, tpr, _ = roc_curve(y, scores)
        axes[1].plot(1 - fpr, tpr, label=label, color=colour, lw=2)
    axes[1].axvline(0.90, color="k", ls="--", lw=1)
    axes[1].set_xlim(0.5, 1.0); axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("Specificity"); axes[1].set_ylabel("Sensitivity")
    axes[1].set_title("Sensitivity vs specificity (test)")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run_experiment(n_patients: int = 1500, seed: int = 20261214,
                   epochs: int = 60, make_plots: bool = True,
                   root: Path = ROOT) -> dict:
    cohort = generate_cohort(n_patients=n_patients, seed=seed)
    train_idx, val_idx, test_idx = split_by_patient(cohort)
    X_train, y_train, meta_train = build_dataset(cohort, train_idx)
    X_val, y_val, meta_val = build_dataset(cohort, val_idx)
    X_test, y_test, meta_test = build_dataset(cohort, test_idx)

    scaler = Standardizer()
    Xtr = scaler.fit_transform(X_train)
    model = MLPClassifier(input_dim=X_train.shape[1], seed=42)
    # Square-root class weighting: helps the minority class without
    # badly distorting predicted probabilities.
    pos_weight = float(np.sqrt((y_train == 0).sum()
                               / max((y_train == 1).sum(), 1)))
    model.fit(Xtr, y_train, X_val=scaler.transform(X_val), y_val=y_val,
              epochs=epochs, pos_weight=pos_weight)
    raw_val = model.predict_proba(scaler.transform(X_val))
    raw_test = model.predict_proba(scaler.transform(X_test))
    # Platt-calibrate the MLP on validation (monotonic: ranking unchanged),
    # so reported probabilities / calibration table are meaningful despite
    # class-weighted training.
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9)
                             / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    mlp_platt = PlattCalibrator().fit(logit(raw_val), y_val)
    p_val = mlp_platt.predict_proba(logit(raw_val))
    p_test = mlp_platt.predict_proba(logit(raw_test))

    base_train = scores_for_samples(cohort, meta_train)
    base_val = scores_for_samples(cohort, meta_val)
    base_test = scores_for_samples(cohort, meta_test)
    platt = PlattCalibrator().fit(base_train, y_train)
    base_p_test = platt.predict_proba(base_test)

    model_eval = _evaluate(y_test, p_test, y_val, p_val, meta_test)
    base_eval = _evaluate(y_test, base_test, y_val, base_val, meta_test)
    leads_model = model_eval.pop("_leads")
    leads_base = base_eval.pop("_leads")

    results = {
        "data": "FULLY SYNTHETIC simulated ICU time-series; no real patients",
        "task": f"predict sepsis onset within next {HORIZON} hours",
        "seed": seed,
        "n_patients": int(cohort.n_patients),
        "sepsis_patients": int(cohort.is_sepsis.sum()),
        "hours_per_patient": int(cohort.hours),
        "vitals": VITALS,
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names(),
        "split_patients": {"train": int(len(train_idx)),
                           "validation": int(len(val_idx)),
                           "test": int(len(test_idx))},
        "samples": {"train": int(len(y_train)), "validation": int(len(y_val)),
                    "test": int(len(y_test))},
        "positive_rate": {"train": float(y_train.mean()),
                          "validation": float(y_val.mean()),
                          "test": float(y_test.mean())},
        "model": "MLP 48-24 ReLU, manual backprop + Adam, square-root class-weighted BCE, "
                 "best-validation weights restored",
        "baseline": "NEWS2-style aggregate score (RR, SpO2, SBP, HR, temp), "
                    "current hour only",
        "temporal_mlp": model_eval,
        "news2_style_baseline": base_eval,
        "calibration_temporal_mlp_test": calibration_table(y_test, p_test),
        "calibration_baseline_platt_test": calibration_table(y_test, base_p_test),
        "training_history_tail": model.history_[-5:],
    }
    if make_plots:
        img_dir = root / "docs" / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        _plot_trajectories(cohort, img_dir / "01_patient_trajectories.png")
        _plot_curves(y_test, p_test, base_test,
                     img_dir / "02_roc_pr_curves.png")
        _plot_lead_and_tradeoff(y_test, p_test, base_test,
                                leads_model, leads_base,
                                img_dir / "03_lead_time_tradeoff.png")
        results["images"] = ["docs/images/01_patient_trajectories.png",
                             "docs/images/02_roc_pr_curves.png",
                             "docs/images/03_lead_time_tradeoff.png"]
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results


def summarise(results: dict) -> str:
    lines = ["Synthetic sepsis early-warning experiment "
             f"({results['n_patients']} patients, "
             f"{results['sepsis_patients']} sepsis)"]
    for key, label in (("temporal_mlp", "Temporal MLP   "),
                       ("news2_style_baseline", "NEWS2-style    ")):
        r = results[key]
        c, lead = r["test_at_threshold"], r["lead_time"]
        lines.append(
            f"{label} ROC-AUC {r['roc_auc']:.4f}  PR-AUC {r['pr_auc']:.4f}  "
            f"sens {c['sensitivity']:.3f} @ spec {c['specificity']:.3f}  "
            f"PPV {c['ppv']:.3f}  median lead "
            f"{lead['median_lead_hours']}h  detection "
            f"{lead['detection_rate']:.3f}")
    return "\n".join(lines)
