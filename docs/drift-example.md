# Drift Detection Example

The CLI compares two CSV files with a `prediction` column. Each file needs at least two finite numeric values.

```bash
python monitor.py --baseline examples/predictions_v1.csv --input examples/predictions_v2.csv
```

A mean shift above the configured threshold or a KS p-value below the configured threshold flags drift. Investigate the source and compare labeled outcomes before concluding model quality changed. This CLI prints results and does not send alerts.

For an integrated synthetic example, see the [network validation guide](https://github.com/benderla/network-attack-detection/blob/main/docs/synthetic-integration-validation.md).
