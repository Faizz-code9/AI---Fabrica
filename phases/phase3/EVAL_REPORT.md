# Phase 3 Diagnostic Evaluation Report

Use the [matched class metrics](MATCHED_CLASSES.md) for the 49-photo comparison and the [style experiments](STYLE_REVIEW.md) for the latest validation results. The 50-photo matrix below is historical.

**Frozen candidate:** `phase2/clip_lora_v4/unfreeze_last2_best.pt` (`open_clip` fp32 Marqo FashionCLIP, LP-FT fine-tuned `resblocks[10:12]+ln_post+proj` on Phase 1 v4, `ep=3, m=0.0, q10` dark-fabric threshold, CPU inference via `phase4/fp32_backend.py`).
**Live baseline:** `marqo/vision_model_quantized.onnx` (INT8) + `experiment/clip_head.npz` (`q18` dark-fabric threshold).

> **Honest scope note:** All datasets below are historical diagnostics or pilot splits — **none** were trained on during Phase 1 v4 (`holdout`, `texture_check`, `mendeley`, `kaggle` are strictly excluded from `train`). A fresh, openly licensed phone-photo set with `≥50` distinct physical items for **each** of Denim, Lace, Satin, Velvet, and unsupported fabrics is still required before claiming full production accuracy.

## Current comparison on identical files

[Paired results](paired_metrics.json) use the exact 49 filenames in [the baseline log](../experiment/holdout_live.csv). The candidate was rerun with unchanged weights and thresholds. The live predictions are historical. On 34 supported items, correct predictions increased from 24 (70.6%) to 29 (85.3%). Five previously withheld images were recognized correctly, three Velvet and two Satin. Two other withheld items, Denim and Velvet, became incorrect Satin suggestions. Denim recall was 6/8, below the proposed 80% target. The candidate took 180.2 ms median and 201.6 ms p95 for warm CPU inference including image processing.

Unsupported errors increased from 2/15 to 3/15. All three were Chiffon predicted as Satin. The additional error was Chiffon_05. The pilot and Kaggle reruns confirmed 43/44 supported with 2/16 unsupported errors and 18/20 Denim with 0/24 unsupported errors respectively. These diagnostics have been reviewed repeatedly and cannot establish general phone accuracy.

## Validation stress test

[Detailed predictions](validation_stress.json) cover the same 37 validation files under six conditions. Each transformed view uses a 1024 px maximum side and JPEG quality 92 unless specified. Changes include the effects of resizing and re-encoding. The 222 predictions represent 37 source files.

| Condition | Correct / 28 supported | Withheld / 28 | Wrong style / 28 | False suggestions / 9 unsupported |
|---|---:|---:|---:|---:|
| Original | 26 | 0 | 2 | 1 |
| JPEG quality 35 | 24 | 3 | 1 | 1 |
| Brightness ×0.55 | 22 | 4 | 2 | 1 |
| Brightness ×1.35 | 23 | 2 | 3 | 1 |
| Gaussian blur | 18 | 8 | 2 | 0 |
| Rotated 90 degrees | 22 | 3 | 3 | 2 |

Blur reduced Velvet from 5/5 to 2/5. Both wrong style predictions under blur were Velvet labeled Satin. A simulated minimum Satin score of 0.70 on original validation images removed two correct suggestions and one wrong suggestion. It left the unsupported error (Lace) unchanged. Keep the existing threshold. The staging prompt helps users check for Chiffon and does not change the scores.

Run `python phase3/stress_validation.py` and `python phase3/run_phase3_diag.py` in the aifabric environment. These regenerate the two current JSON reports. Preserve the original report below for comparison.

## Historical evaluation on 50 catalogue files

The original run included an extra Lace file. Use the paired results above for baseline comparisons.

## Side-by-side summary vs. live baseline

| Evaluation set | Metric | Live baseline (`INT8, q18`) | Candidate (`fp32, q10`) | 95% Wilson CI (candidate) |
|---|---|---:|---:|---|
| **`holdout` (FabNet)** | Supported correct | `24/34 (70.6%)` | **`30/35 (85.7%)`**\* | `[70.6%, 93.7%]` |
| **`holdout` (FabNet)** | Unsupported withheld / FP | `13/15` (FP `2/15 = 13.3%`) | `12/15` (FP `3/15 = 20.0%`) | FP `[7.1%, 45.2%]` |
| **`holdout` (FabNet)** | Macro F1 (5-class) | — | **`86.5%`** | — |
| **`pilot_test` (v4, n=60)** | Supported correct | `23/44 (52.3%)` | **`43/44 (97.7%)`** | `[88.2%, 99.6%]` |
| **`pilot_test` (v4, n=60)** | Unsupported FP | `0/16 (0.0%)` | `2/16 (12.5%)` | `[3.5%, 36.0%]` |
| **`pilot_test` (v4, n=60)** | Macro F1 (5-class) | `66.3%` | **`94.3%`** | — |
| **`kaggle_phone` (Galaxy A34)** | Denim recall | `1/20 (5.0%)` | **`18/20 (90.0%)`** | `[69.9%, 97.2%]` |
| **`kaggle_phone` (Galaxy A34)** | Unsupported FP (`canvas`/`cord`/`fleece`) | `2/24 (8.3%)` | **`0/24 (0.0%)`** | `[0.0%, 13.8%]` |
| **`kaggle_phone` (Galaxy A34)** | Shown precision | `33.3%` | **`94.7%`** | — |
| **`mendeley` (Spot, 30 Samsung)** | Non-fabric warning on textiles | `4/30` | **`2/30`** (`-50%`!) | — |
| **`texture_check` (DTD, 24)** | Withheld / `lacelike → Lace` | `18/24` withheld (`6` Lace) | **`19/24` withheld (`4/4` lacelike)** | — |
| **Non-fabric (`china`, `flower`)** | Rejected as non-fabric | Both warned | **Both warned** | — |
| **End-to-end CPU latency** | Median / p95 | `190.1 / 490.5 ms` | **`178.8 / 219.2 ms`** | `2.2×` tighter p95 |

\*`holdout` count is `35` supported + `15` unsupported (`50` unique SHA-256 inside `holdout/` itself; `experiment/REPORT.md` had `34` because 1 Lace file duplicated `visual_pilot`).

## Per-class breakdown (`holdout`, `n=50`)

| Class | Precision | Recall | Support |
|---|---:|---:|---:|
| Denim | `1.000` | `0.750` | 8 |
| Lace | `1.000` | `1.000` | 4 |
| Satin | `0.667` | `0.909` | 11 |
| Velvet | `0.909` | `0.833` | 12 |
| Other | `0.857` | `0.800` | 15 |

Confusion matrix `[Denim, Lace, Satin, Velvet, Other]`:
```
[[6, 0, 1, 0, 1],
 [0, 4, 0, 0, 0],
 [0, 0, 10, 1, 0],
 [0, 0, 1, 10, 1],
 [0, 0, 3, 0, 12]]
```

## Remaining risks & release-goal checklist

| Proposed release goal | Measured evidence | Status |
|---|---|---|
| ≥85% supported accuracy | `pilot_test` **97.7%**, `holdout` **85.7%**, `kaggle_phone` Denim **90.0%** | **Met on pilot/diagnostic** *(wide CIs; phone Lace/Satin/Velvet untested)* |
| ≥80% recall per supported class | `pilot_test`: **100% / 100% / 89% / 100%**; `holdout`: Denim **75%**, Lace **100%**, Satin **91%**, Velvet **83%** | **Almost met** *(holdout Denim 6/8; phone L/S/V untested)* |
| ≤10% false suggestions on unsupported | `kaggle_phone` **0.0% (0/24)**, `pilot_test` **12.5% (2/16)**, `holdout` **20.0% (3/15)** | **Mixed** *(phone hard negs 0%; FabNet catalogue Satin FPs 3/15)* |
| Responsive local CPU use | **178.8 ms median / 219.2 ms p95** (cold start **2.6 s**) | **Met** *(faster than live baseline)* |

Original results are archived in [diagnostic_metrics.json](diagnostic_metrics.json).
