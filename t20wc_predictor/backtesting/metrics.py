"""Evaluation metrics for T20I probability predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def brier_score(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean((predicted - actual) ** 2))


def log_loss(predicted: np.ndarray, actual: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(predicted, eps, 1 - eps)
    return float(-np.mean(actual * np.log(p) + (1 - actual) * np.log(1 - p)))


def calibration_error(
    predicted: np.ndarray, actual: np.ndarray, n_bins: int = 10
) -> float:
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(predicted)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (predicted >= lo) & (predicted < hi)
        n = mask.sum()
        if n > 0:
            avg_pred = predicted[mask].mean()
            avg_actual = actual[mask].mean()
            ece += (n / total) * abs(avg_pred - avg_actual)
    return float(ece)


def accuracy(predicted: np.ndarray, actual: np.ndarray, threshold: float = 0.5) -> float:
    pred_labels = (predicted >= threshold).astype(int)
    return float(np.mean(pred_labels == actual))


def generate_report(results_df: pd.DataFrame) -> dict:
    actual = results_df["actual_outcome"].values
    report = {"n_matches": len(results_df)}

    for prob_col, label in [
        ("p_predicted", "baseline"),
        ("p_adjusted", "adjusted"),
        ("p_calibrated", "calibrated"),
    ]:
        if prob_col not in results_df.columns:
            continue
        pred = results_df[prob_col].values
        report[f"{label}_brier"] = round(brier_score(pred, actual), 4)
        report[f"{label}_log_loss"] = round(log_loss(pred, actual), 4)
        report[f"{label}_ece"] = round(calibration_error(pred, actual), 4)
        report[f"{label}_accuracy"] = round(accuracy(pred, actual), 4)

    naive = np.full_like(actual, 0.5, dtype=float)
    report["naive_brier"] = round(brier_score(naive, actual), 4)
    report["naive_log_loss"] = round(log_loss(naive, actual), 4)

    return report


def print_report(report: dict) -> None:
    print("\n" + "=" * 60)
    print("T20 World Cup Win Probability Model - Evaluation Report")
    print("=" * 60)
    print(f"Total matches evaluated: {report['n_matches']}")
    print()
    print(f"{'Naive (50/50):':<25} Brier={report['naive_brier']:.4f}  "
          f"LogLoss={report['naive_log_loss']:.4f}")
    print("-" * 60)

    for stage in ["baseline", "adjusted", "calibrated"]:
        brier_key = f"{stage}_brier"
        if brier_key not in report:
            continue
        print(
            f"{stage.capitalize():<25} "
            f"Brier={report[brier_key]:.4f}  "
            f"LogLoss={report[f'{stage}_log_loss']:.4f}  "
            f"ECE={report[f'{stage}_ece']:.4f}  "
            f"Acc={report[f'{stage}_accuracy']:.1%}"
        )

    if "calibrated_brier" in report:
        improvement = report["naive_brier"] - report["calibrated_brier"]
        pct = improvement / report["naive_brier"] * 100
        print(f"\nBrier improvement over naive: {improvement:.4f} ({pct:.1f}%)")

    print("=" * 60)
