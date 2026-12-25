# Fabric recognition on 49 matched catalogue photos

Rows show the actual style. Columns count the first prediction. Other in a prediction column means the scanner withheld a suggestion. A withheld answer counts as a miss on a supported style and a correct rejection on an unsupported photo.

Precision measures how often a prediction was correct. Recall measures how often the model recognized a given style. The comparison excludes the extra Lace entry from the older 50-image report. These repeatedly reviewed images cannot establish accuracy on new phone photos.

## Staging v4

| Actual / first prediction | Denim | Lace | Satin | Velvet | Other | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Denim | 6 | 0 | 1 | 0 | 1 | 100.0% | 75.0% |
| Lace | 0 | 3 | 0 | 0 | 0 | 100.0% | 100.0% |
| Satin | 0 | 0 | 10 | 1 | 0 | 66.7% | 90.9% |
| Velvet | 0 | 0 | 1 | 10 | 1 | 90.9% | 83.3% |
| Other | 0 | 0 | 3 | 0 | 12 | 85.7% | 80.0% |

Overall accuracy was 41/49 (83.7%). Supported styles scored 29/34 (85.3%). Unsupported photos received a suggestion in 3/15 cases.

## Original baseline

| Actual / first prediction | Denim | Lace | Satin | Velvet | Other | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Denim | 6 | 0 | 0 | 0 | 2 | 100.0% | 75.0% |
| Lace | 0 | 3 | 0 | 0 | 0 | 100.0% | 100.0% |
| Satin | 0 | 0 | 8 | 1 | 2 | 80.0% | 72.7% |
| Velvet | 0 | 0 | 0 | 7 | 5 | 87.5% | 58.3% |
| Other | 0 | 0 | 2 | 0 | 13 | 59.1% | 86.7% |

Overall accuracy was 37/49 (75.5%). Supported styles scored 24/34 (70.6%). Unsupported photos received a suggestion in 2/15 cases.

[Staging predictions](paired_metrics.json) · [Baseline predictions](../../experiment/holdout_live.csv) · [Rebuild this table](paired_report.py)
