import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.monitoring.config import DEFAULT_CONFIG, load_thresholds, validate_thresholds


def read_predictions(path):
    frame = pd.read_csv(path)
    if "prediction" not in frame:
        raise ValueError("CSV must contain a prediction column")
    try:
        values = pd.to_numeric(frame["prediction"], errors="raise").astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction values must be numeric") from exc
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("prediction must contain at least two finite values")
    return values


def check_drift(baseline_path, new_path, mean_threshold=None, p_value_threshold=None, output_format="text"):
    if mean_threshold is None or p_value_threshold is None:
        default_mean, default_p = load_thresholds(DEFAULT_CONFIG)
        mean_threshold = default_mean if mean_threshold is None else mean_threshold
        p_value_threshold = default_p if p_value_threshold is None else p_value_threshold
    validate_thresholds(mean_threshold, p_value_threshold)
    if output_format not in ("text", "json"):
        raise ValueError("Unsupported output format")

    baseline = read_predictions(baseline_path)
    new = read_predictions(new_path)
    baseline_mean = baseline.mean()
    new_mean = new.mean()
    mean_shift = new_mean - baseline_mean
    std_shift = new.std() - baseline.std()
    ks_statistic, p_value = ks_2samp(baseline, new)
    mean_drift = abs(mean_shift) > mean_threshold
    ks_drift = p_value < p_value_threshold
    drift_detected = mean_drift or ks_drift
    result = {
        "schema_version": 1,
        "baseline_mean": float(baseline_mean),
        "current_mean": float(new_mean),
        "mean_shift": float(mean_shift),
        "std_shift": float(std_shift),
        "ks_statistic": float(ks_statistic),
        "ks_p_value": float(p_value),
        "mean_drift": bool(mean_drift),
        "ks_drift": bool(ks_drift),
        "drift_detected": bool(drift_detected),
    }
    # Reject overflow instead of emitting nonstandard JSON.
    encoded = json.dumps(result, allow_nan=False)
    if output_format == "json":
        print(encoded)
    else:
        print("Drift Check Results:")
        print(f"- Baseline Mean: {baseline_mean:.2f}")
        print(f"- New Mean: {new_mean:.2f}")
        print(f"- Mean Shift: {mean_shift:.2f}")
        print(f"- Std Shift: {std_shift:.2f}")
        print(f"- KS Statistic: {ks_statistic:.4f}")
        print(f"- KS p-value: {p_value:.6f}")
        print(f"- Mean Drift Detected: {'YES' if mean_drift else 'NO'}")
        print(f"- KS Drift Detected: {'YES' if ks_drift else 'NO'}")
        print(f"- Drift Detected: {'YES' if drift_detected else 'NO'}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args()
    try:
        mean, p_value = load_thresholds(args.config)
        check_drift(args.baseline, args.input, mean, p_value, args.format)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
