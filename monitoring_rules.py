import math

from src.monitoring.config import load_thresholds


def check_drift(p_value):
    if not math.isfinite(p_value) or not 0 <= p_value <= 1:
        raise ValueError("p_value must be between 0 and 1")
    _, threshold = load_thresholds()
    return "drift detected" if p_value < threshold else "no drift"
