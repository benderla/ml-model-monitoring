import math
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "monitoring_config.yaml"


def validate_thresholds(mean_threshold, p_value_threshold):
    if not math.isfinite(mean_threshold) or mean_threshold < 0:
        raise ValueError("mean_threshold must be finite and nonnegative")
    if not math.isfinite(p_value_threshold) or not 0 <= p_value_threshold <= 1:
        raise ValueError("p_value_threshold must be between 0 and 1")


def load_thresholds(path=DEFAULT_CONFIG):
    try:
        with open(path, encoding="utf-8") as source:
            settings = yaml.safe_load(source)["drift_detection"]
        if settings["statistical_test"] != "ks_test":
            raise ValueError("Only ks_test is supported")
        mean = float(settings["mean_threshold"])
        p_value = float(settings["p_value_threshold"])
        validate_thresholds(mean, p_value)
        return mean, p_value
    except (KeyError, TypeError, yaml.YAMLError) as exc:
        raise ValueError("Invalid drift_detection configuration") from exc
