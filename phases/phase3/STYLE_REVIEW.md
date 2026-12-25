# Fabric recognition review · 25 December 2026

**Keep the current v4 classifier.** Each alternative lost at least one correct first choice on the original validation photos. None improved Denim recognition there. The existing Satin review and manual correction remain important.

## What changed in the experiment

The trial used the frozen v4 encoder, 601 training images and 37 validation images from the audited manifest. All 222 validation decisions across six conditions matched the previous v4 log before comparing alternatives. Each condition is another view of the same photos.

The new logistic classifier separated the 24 training images explicitly tagged Chiffon from the other unsupported images. The training weights reduce the influence of repeated views in each group and balance six classes. A Chiffon result always maps back to unsupported for automatic recognition.

- **Chiffon check** withheld a first-choice Satin prediction when the new classifier predicted Chiffon.
- **Blend** averaged the original and new class probabilities after merging Chiffon into Other.
- **Mirror and quarter turn** averaged v4 outputs before softmax for the original crop and one transformed view. Both preserved the original quality and non-fabric checks.

## Results

Each cell shows correct first choices out of 28 supported photos followed by false suggestions out of nine unsupported photos. Higher is better for the first number. Lower is better for the second.

| Condition | v4 | Chiffon check | Blend | Mirror | Quarter turn |
|---|---:|---:|---:|---:|---:|
| Original | 26 / 1 | 25 / 1 | 25 / 2 | 24 / 2 | 23 / 2 |
| JPEG quality 35 | 24 / 1 | 23 / 1 | 24 / 1 | 22 / 1 | 21 / 0 |
| Dim | 22 / 1 | 21 / 1 | 21 / 1 | 22 / 1 | 21 / 1 |
| Bright | 23 / 1 | 23 / 1 | 23 / 0 | 23 / 0 | 23 / 0 |
| Blur | 18 / 0 | 18 / 0 | 17 / 0 | 18 / 0 | 18 / 0 |
| Rotated | 22 / 2 | 21 / 1 | 22 / 0 | 23 / 2 | 22 / 1 |

Only two validation photos were explicitly tagged Chiffon. Neither triggered a false Satin prediction on the original view. The new check withheld a real Satin example. It prevented one rotated Chiffon error but also lost a supported result. This is too little evidence to justify deployment. The [49-photo catalogue comparison](MATCHED_CLASSES.md) is a separate diagnostic.

The pilot test and independent phone reserve were excluded from this experiment. The next useful evidence is an independently labelled set of dark and faded Denim, sheer Chiffon, glossy Satin and adjacent styles under varied phone lighting. Keep images of the same physical item together.

## Reproduction

From the repository root in the configured CUDA environment, run the following with the cached Marqo model, v4 checkpoint and local dataset present.

```powershell
python phases/phase3/style_features.py
python phases/phase3/style_trial.py
python phases/phase3/style_views.py
```

The [classifier results](style_trial.json) and [two-view results](style_views.json) include confusion matrices in Denim, Lace, Satin, Velvet, Other order. Rows represent actual labels. Columns represent the first suggestion, including withheld results under Other. Trial weights and features remain under `.runtime/style_trial`.
