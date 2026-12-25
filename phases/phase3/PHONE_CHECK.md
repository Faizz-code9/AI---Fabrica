# Second Galaxy A34 diagnostic · 25 December 2026

The staging classifier recognized **7 of 8 Denim photos**. It made two false suggestions on 18 unsupported photos, both Corduroy labelled Denim. The source includes no Lace, Satin or Velvet in this sample.

| Measure | Original baseline | Staging v4 |
|---|---:|---:|
| Denim recognized | 2/8 | 7/8 |
| Corduroy incorrectly called Denim | 2/7 | 2/7 |
| Canvas or Fleece incorrectly accepted | 0/11 | 0/11 |
| Correct including rejection | 18/26 | 23/26 |

The v4 model withheld one Denim photo. Both versions made two Corduroy errors, with one shared error. The observed false suggestion rate of 2/18 (11.1%) exceeds the proposed 10% limit. This small same-source diagnostic cannot establish performance across phones.

## Method

The [Kaggle fabric classification dataset](https://www.kaggle.com/datasets/fabricclassbd/fabric-classification) supplied the photos. Seed 20261225 selected 24 Denim and eight each of Corduroy, Canvas and Fleece after excluding the original 44 filenames. All 48 JPEGs had Galaxy A34 5G camera metadata. The audit excluded 22 potential near-duplicates at perceptual hash distance six or less, including 16 Denim. This conservative filter may also exclude unrelated plain fabric. Physical swatch independence remains unknown.

Both models used the same 26 photos. No model or threshold was updated. Keep the images local for evaluation only. The separate 13-photo Commons reserve remains unscored.

[Selection and exclusions](phone_sample.json) · [Baseline predictions](phone_baseline.json) · [Staging predictions](phone_diagnostic.json)

Run from the project root with the base environment for the first three commands and aifabric for the last one. Downloading requires network access.

```powershell
python phases/phase3/phone_diagnostic.py download
python phases/phase3/phone_diagnostic.py audit
python phases/phase3/phone_diagnostic.py baseline
& "$HOME\miniconda3\envs\aifabric\python.exe" phases/phase3/phone_diagnostic.py evaluate
```
