# ML Model Monitoring

This CLI compares two sets of prediction scores using mean shift and a
Kolmogorov-Smirnov test. It flags drift when either the absolute mean shift
exceeds its threshold or the KS p-value falls below its threshold.

## Run

Use Python 3.12 and install `requirements-ci.txt`.

```bash
python monitor.py --baseline examples/predictions_v1.csv --input examples/predictions_v2.csv
```

Each CSV must have a `prediction` column with at least two finite numeric
values. Invalid input exits with an error. The CLI reads
`config/monitoring_config.yaml` by default. Use `--config PATH` to select
another file with the same `drift_detection` fields.

## Interpret results

A drift flag is a reason to investigate. It does not establish a loss of
model accuracy. Measure performance with labels or other outcome evidence.
The OR rule can flag a case when only one signal fires. Its false-positive
rate has not been measured here.

This repo prints results. Automated alerts, retraining and deployment are
possible follow-up work.

## Verify

Run `python -m pytest -q`. Tests cover drift, no drift, invalid input,
threshold boundaries and configuration selection.


### Dependency environments

The default `requirements.txt` uses the pinned CI lock and excludes Pillow and notebook tools. 

Research and plotting dependencies are optional. Install `requirements-research.in` in a separate virtual environment when working with notebooks. These tools may install Pillow. Avoid processing untrusted images in that environment until the upstream advisory is resolved. See [the advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) and issue #8.

## Integration example

The [network detection demo](https://github.com/benderla/network-attack-detection/blob/main/docs/synthetic-integration-validation.md) runs this CLI on synthetic API scores. Drift detection alone does not measure accuracy or trigger a deployed alert.

### Machine-readable drift output

Add `--format json` to the monitor command for a single JSON object.
Schema version 1 includes `drift_detected`, `mean_drift`, `ks_drift`,
the means and shifts, and the KS statistic and p-value. The default remains
human-readable text. Invalid input exits with status 2. Drift is a signal
for review and does not establish model quality or trigger retraining.
