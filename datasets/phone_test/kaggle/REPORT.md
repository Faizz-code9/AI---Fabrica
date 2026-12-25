# External phone-photo check

[Fabric Classification on Kaggle](https://www.kaggle.com/datasets/fabricclassbd/fabric-classification), source account fabricclassbd. The publisher describes mobile factory photographs from a Samsung Galaxy A34. License listed as unknown in the API. Keep local evaluation separate from training and redistribution.

The seeded sample (49) contains 44 unique JPEG files. No images were used to fit the classifier. Repeated physical swatches may occur. Only denim overlaps the supported styles. No estimates for satin, velvet or lace are possible.

| Actual | Count | Current denim suggestions | Three-view denim suggestions |
|---|---:|---:|---:|
| Denim | 20 | 1 | 0 |
| Corduroy | 8 | 2 | 2 |
| Fleece | 8 | 0 | 0 |
| Canvas | 8 | 0 | 0 |

All remaining outputs were withheld. The single-view scanner withheld 18 denim photos as unsupported and one as possibly non-fabric. Both approaches withheld 22/24 out-of-scope photos. The alternative averages normalized embeddings of the main view and two closer views before applying the same head. It was not promoted.

Run python compare_phone.py to reproduce comparison.csv. Retain these photos as an external diagnostic. Use separate, licensed phone data with physical swatch identifiers for training and fresh final evaluation. Compare head-only training against partial fine-tuning using the same splits. Track recall by style, unsupported false suggestions and the fraction of photos receiving suggestions.
