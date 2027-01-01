import subprocess
import sys

import pandas as pd
import pytest

from monitor import check_drift


def write_predictions(path, values):
    pd.DataFrame({"prediction": values}).to_csv(path, index=False)
    return str(path)


def test_identical_distributions_do_not_flag_drift(tmp_path, capsys):
    baseline = write_predictions(tmp_path / "baseline.csv", [0.1, 0.2, 0.3, 0.4])
    current = write_predictions(tmp_path / "current.csv", [0.1, 0.2, 0.3, 0.4])
    check_drift(baseline, current)
    output = capsys.readouterr().out
    assert "Mean Drift Detected: NO" in output
    assert "KS Drift Detected: NO" in output
    assert "Drift Detected: NO" in output


def test_shifted_distributions_flag_drift(tmp_path, capsys):
    baseline = write_predictions(tmp_path / "baseline.csv", [0.1] * 20)
    current = write_predictions(tmp_path / "current.csv", [0.9] * 20)
    check_drift(baseline, current)
    output = capsys.readouterr().out
    assert "Mean Drift Detected: YES" in output
    assert "KS Drift Detected: YES" in output
    assert "Drift Detected: YES" in output


def test_threshold_equality_does_not_flag_mean_drift(tmp_path, capsys):
    baseline = write_predictions(tmp_path / "baseline.csv", [0.0] * 3)
    current = write_predictions(tmp_path / "current.csv", [0.5] * 3)
    check_drift(baseline, current, mean_threshold=0.5, p_value_threshold=0)
    assert "Drift Detected: NO" in capsys.readouterr().out


@pytest.mark.parametrize("csv", ["other\n1\n", "prediction\n", "prediction\nnope\n", "prediction\ninf\n", "prediction\n1\n\nNaN\n"])
def test_invalid_predictions_are_rejected(tmp_path, csv):
    invalid = tmp_path / "invalid.csv"
    invalid.write_text(csv)
    valid = write_predictions(tmp_path / "valid.csv", [0.1, 0.2])
    with pytest.raises(ValueError):
        check_drift(valid, str(invalid))


@pytest.mark.parametrize("mean_threshold,p_value_threshold", [(-1, 0.05), (0.05, -1), (0.05, 1.1), (float("nan"), 0.05)])
def test_invalid_thresholds_are_rejected(tmp_path, mean_threshold, p_value_threshold):
    valid = write_predictions(tmp_path / "valid.csv", [0.1, 0.2])
    with pytest.raises(ValueError):
        check_drift(valid, valid, mean_threshold, p_value_threshold)


def test_cli_reports_invalid_input(tmp_path):
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("other\n1\n")
    valid = write_predictions(tmp_path / "valid.csv", [0.1, 0.2])
    result = subprocess.run([sys.executable, "monitor.py", "--baseline", valid, "--input", str(invalid)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "prediction" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_uses_selected_configuration(tmp_path):
    baseline = write_predictions(tmp_path / "baseline.csv", [0.0] * 20)
    current = write_predictions(tmp_path / "current.csv", [0.1] * 20)
    config = tmp_path / "config.yaml"
    config.write_text("drift_detection:\n  statistical_test: ks_test\n  mean_threshold: 0.5\n  p_value_threshold: 0\n")
    result = subprocess.run(
        [sys.executable, "monitor.py", "--baseline", baseline, "--input", current, "--config", str(config)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0
    assert "Drift Detected: NO" in result.stdout


def test_mean_or_ks_can_flag_drift(tmp_path, capsys):
    baseline = write_predictions(tmp_path / "baseline.csv", [0.0, 0.0])
    current = write_predictions(tmp_path / "current.csv", [0.1, 0.1])
    check_drift(baseline, current)
    output = capsys.readouterr().out
    assert "Mean Drift Detected: YES" in output
    assert "KS Drift Detected: NO" in output
    assert "Drift Detected: YES" in output


def test_invalid_configuration_is_rejected(tmp_path):
    from src.monitoring.config import load_thresholds

    config = tmp_path / "invalid.yaml"
    for content in [
        "drift_detection: {}",
        "drift_detection: {statistical_test: ks_test, mean_threshold: -1, p_value_threshold: 0.05}",
        "drift_detection: {statistical_test: unknown, mean_threshold: 0.1, p_value_threshold: 0.05}",
    ]:
        config.write_text(content)
        with pytest.raises(ValueError):
            load_thresholds(config)


def test_ks_only_can_flag_drift(tmp_path, capsys):
    baseline = write_predictions(tmp_path / "baseline.csv", [0.0, 2.0] * 30)
    current = write_predictions(tmp_path / "current.csv", [1.0] * 60)
    check_drift(baseline, current)
    output = capsys.readouterr().out
    assert "Mean Drift Detected: NO" in output
    assert "KS Drift Detected: YES" in output
    assert "Drift Detected: YES" in output


def test_python_default_uses_configuration(tmp_path, monkeypatch, capsys):
    import monitor

    config = tmp_path / "config.yaml"
    config.write_text("drift_detection: {statistical_test: ks_test, mean_threshold: 0.5, p_value_threshold: 0}")
    monkeypatch.setattr(monitor, "DEFAULT_CONFIG", config)
    baseline = write_predictions(tmp_path / "baseline.csv", [0.0] * 20)
    current = write_predictions(tmp_path / "current.csv", [0.1] * 20)
    monitor.check_drift(baseline, current)
    assert "Drift Detected: NO" in capsys.readouterr().out


def test_cli_json_contract(tmp_path):
    import json

    baseline = write_predictions(tmp_path / "baseline.csv", [0.1] * 20)
    current = write_predictions(tmp_path / "current.csv", [0.9] * 20)
    result = subprocess.run(
        [sys.executable, "monitor.py", "--baseline", baseline, "--input", current, "--format", "json"],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(result.stdout)
    assert report["schema_version"] == 1
    assert report["drift_detected"] is True
    assert report["mean_drift"] is True
    assert report["baseline_mean"] == pytest.approx(0.1)
    assert report["current_mean"] == pytest.approx(0.9)
