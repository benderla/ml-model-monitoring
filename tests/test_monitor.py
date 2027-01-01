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
