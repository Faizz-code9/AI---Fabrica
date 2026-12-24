# Textile Loop AI screening pilot

Run `python predict.py "photo.jpg"` from the project folder. Use a clear close-up, choose a ranked match or type a manual category. Enter skips. Use the largest clean, intact rectangle for sizing. The dimensions are examples and the sewing ideas have not been physically tested.

## Decision

Keep denim, lace, velvet and satin for automatic suggestions. Manual choices also include corduroy, fleece, mesh, chiffon, knitted and terry cloth. No terry tags were found. Predictions describe appearance only.

The nine-label experiment matched 73/132 catalogue tags at rank one. On the original 60, it matched 47 versus 50 with four labels. New labels matched 0/15 corduroy, 7/14 fleece, 8/13 mesh, 5/15 chiffon and 6/15 knit.

The four-label screening flow withheld results on 9/60 supported and 58/72 unsupported photos. Of 65 displayed first choices, 44 matched the catalogue tag. The remaining 21 include 14 unsupported photos. Two scikit-learn sample images (flower and china) triggered non-fabric warnings. These checks are heuristics, not calibrated probabilities. Always confirm. Trial on new phone photos before claiming field performance.

## Reproduction

[FabNet-3k](https://github.com/kolon3d-prog/FabNet-3k) by Isadchenko Yevhen (2026), CC BY 4.0. See visual_pilot/sources.csv and expanded/sources.csv. New samples use seed 2026, whole-word filename tags and the original catalogue images. Fleece_08 duplicates Fleece_04 and was excluded by hash. Product variants can remain. This is exploratory data used to select categories.

With saved images, run `python cache_features.py` then `python compare.py` and `python test_screening.py`. Regenerate cached vectors if weights or images change. The CSVs contain pre-screening rankings even when warnings hide the list in the CLI. The nine-label and active runs encode different prompt batches using quantized ONNX. Earlier four-way results are pilot data.
