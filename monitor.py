import argparse
import math

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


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


def check_drift(baseline_path, new_path, mean_threshold=0.05, p_value_threshold=0.05):
    if not math.isfinite(mean_threshold) or mean_threshold < 0:
        raise ValueError("mean_threshold must be finite and nonnegative")
    if not math.isfinite(p_value_threshold) or not 0 <= p_value_threshold <= 1:
        raise ValueError("p_value_threshold must be between 0 and 1")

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    try:
        check_drift(args.baseline, args.input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
