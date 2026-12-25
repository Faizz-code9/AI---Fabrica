# Textile Loop AI | Project review

Historical snapshot. See the [current slide-by-slide checklist](../CORE_FEATURES.md) for the fine-tuned model, 50 guides and updated evaluation.

Reviewed against Textile_Loop_AI_Updated_Editable.pptx. The original slides remain unchanged.

| Slides | Requirement | Status and evidence |
|---|---|---|
| 1–5, 8 | Background, literature, problem and motivation | Context. Literature survey techniques such as segmentation and automated defect detection are not promised prototype modules. No waste reduction has been measured. |
| 6–9 | Visual classification with size and condition | Implemented. Users confirm a style. Fibre composition cannot be established from a photo. |
| 10–11 | Stack and methodology | Changed. HTML5, Tailwind and FastAPI with locally quantized Marqo FashionCLIP via ONNX Runtime. A third-party CNN was evaluated. No project-specific CNN transfer learning, train/validation/test split or fine-tuning was completed. |
| 12–13, 15 | Capture or upload, validation, retry, preprocessing and prediction | Implemented. JPEG, PNG or WebP, 10 MB and 24 MP limits. Poor images or uncertain matches get retry and manual choices. Model input uses a 224 px square crop and normalization. Camera tested with a simulated device. |
| 12–13, 15 | Recommendation and results | Implemented at prototype depth. Four automatic styles, ten manual choices, one main guide per style. Uses one clean rectangle in either orientation. Damage restricts measurements to intact material. Cleaning or repair pauses the recommendation. Small pieces get a collage suggestion. |
| 14 | Integration, suitability and usability evaluation | Partial. Browser tests cover correction, rotation, inadequate size and repair. Feedback controls store helpfulness votes locally. Physical sewing trials, fresh phone photographs and human usability sessions remain open. |
| Beyond the slides | Accounts and dashboard | Sign in, change display name, count scans, reopen the last ten results, save or remove guides. Photos are not stored. History records the original ranked suggestions, not later corrections or sizes. |

## Screening evaluation

Source is expanded/active.csv. The 132 distinct catalogue photos from FabNet-3k were used for development. They do not constitute an independent field evaluation. Each row below is a catalogue tag. Columns are first suggestions after screening. Other contains five unsupported styles. Withheld includes both quality and model warnings.

| Actual | Denim | Lace | Satin | Velvet | Withheld | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Denim | 13 | 0 | 1 | 0 | 1 | 86.7% |
| Lace | 1 | 9 | 0 | 1 | 4 | 60.0% |
| Satin | 1 | 0 | 13 | 0 | 1 | 86.7% |
| Velvet | 0 | 1 | 2 | 9 | 3 | 60.0% |
| Other | 1 | 2 | 9 | 2 | 58 | — |
| Precision | 81.3% | 75.0% | 52.0% | 75.0% | — | — |

The four-way classifier alone matched 50/60 supported examples before screening. Across the mixed set the app displayed a suggestion on 65/132 photos. The first suggestion matched 44/65 (67.7%). Of 72 unsupported photos, 58 triggered warnings. Nine unsupported samples were labelled satin. This makes satin a priority for further validation.

## Next validation

Use new phone photos and keep all views of each physical item together. Include unsupported materials and unrelated images. Ask participants to scan an item, correct a mismatch, measure usable fabric, select and save a guide, then return to it. Record task completion, mistakes, perceived ease and whether the cut fits when physically tried. Keep these results separate from the development set.
