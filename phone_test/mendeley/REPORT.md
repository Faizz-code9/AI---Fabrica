# Phone image test

[FabricSpotDefect v1](https://doi.org/10.17632/6574nhzm8x.1) by Sumaya, Farzana Islam, Md. Fahad Monir and Ashraful Islam, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original test split. Local sample files renamed by Mendeley ID. See credit.json and manifest.json for attribution and checksums.

The collection script randomly chose 30 JPEGs with seed 91. All 30 were distinct by SHA-256 and matched the archive metadata. The app analysis function processed these without recording account history or training on the photos.

| Scanner response | Count |
|---|---:|
| Lace | 4 |
| Denim | 1 |
| Possible unsupported fabric | 21 |
| Possible non-fabric photo | 4 |

The suggestion rate was 5/30 (16.7%). The annotations describe spots, so the study cannot determine style accuracy. The four non-fabric warnings on textile photos show why the scanner needs a manual path. Results are specific to this sample of defect photos. A follow-up accuracy study needs independently labelled styles.

From the project root run python test_phone_set.py to reproduce results.csv from the saved photos. Run python collect_phone.py only to retrieve the sample again.
