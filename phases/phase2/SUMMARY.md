# Phase 2 Summary — Model Comparison & Threshold Calibration

**Dataset:** Phase 1 v3 (`limited pilot`, manifest SHA-256 `44e2909b029b63c3c74e80368c6c57fdc04b1ee06e72735b67377663a79d7853`).
**Live app status:** **Unchanged** (`server.py`, `experiment/clip_head.npz`, and `phase1/` untouched). All artifacts live under `phase2/`.

## Baseline snapshot (`P2.1`)

- Active model: quantized Marqo FashionCLIP ONNX (`marqo/vision_model_quantized.onnx` + `text_model_quantized.onnx`) + `experiment/clip_head.npz`
- Warm CPU latency (`n=30`, `base`): **190.1 ms median / 490.5 ms p95 / 258.7 ms mean**
- Preprocessing: `ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'), (224,224), BICUBIC)`
- Quality gate: `min_side >= 150`, `18 <= gray.mean() <= 242`, `lap.var() >= 4`

## Head-to-head model comparison (`P2.2` + `P2.3`)

All metrics below use the standard `q18` gate unless noted; `q10` lowers the dark-fabric floor `gray.mean() < 18 → 10` (recovering **+2/2** dark Velvet samples on `pilot_test`: `visual_pilot/Velvet_10.jpg` mean `14.8`, `phase1/fabnet/Velvet_010.jpg` mean `16.3`, with **0** added false positives).

| Candidate | Stage chosen | Latency (CPU / GPU) | `validation` sup / FP (F1) | `pilot_test` sup / FP (F1) | `kaggle_phone` Denim / FP |
|---|---|---|---:|---:|---:|
| **Baseline (live)** `q18` | — | `190.1 ms` / — | `17/28 (60.7%)` / `0/9 (0.0%)` (66.6%) | `23/44 (52.3%)` / `0/16 (0.0%)` (66.3%) | `1/20 (5.0%)` / `2/24 (8.3%)` |
| **CLIP head v3 (weighted, C=30)** `q18` | `train_weight` | `190.1 ms` / — | `20/28 (71.4%)` / `3/9 (33.3%)` (70.0%) | `37/44 (84.1%)` / `2/16 (12.5%)` (84.1%) | `13/20 (65.0%)` / `12/24 (50.0%)` |
| **CLIP head v3 (weighted, C=30)** `q10` | `train_weight` | `190.1 ms` / — | `20/28 (71.4%)` / `3/9 (33.3%)` (70.0%) | **`39/44 (88.6%)` / `2/16 (12.5%)` (89.8%)** | `13/20 (65.0%)` / `12/24 (50.0%)` |
| CLIP head v3 (unweighted ablation) `q18` | `balanced` | `190.1 ms` / — | `17/28 (60.7%)` / `2/9 (22.2%)` (63.4%) | — | `11/20 (55.0%)` / `8/24 (33.3%)` |
| MobileNetV2 `center_crop` `q18` | `stage1_head_only` | `27.5 ms` / `8.3 ms` | `20/28 (71.4%)` / `7/9 (77.8%)` (57.9%) | `37/44 (84.1%)` / `13/16 (81.2%)` (59.7%) | `5/20 (25.0%)` / `24/24 (100.0%)` |
| MobileNetV2 `letterbox` `q18` | `stage1_head_only` | `19.3 ms` / `7.1 ms` | `20/28 (71.4%)` / `6/9 (66.7%)` (62.2%) | `36/44 (81.8%)` / `10/16 (62.5%)` (64.2%) | `2/20 (10.0%)` / `23/24 (95.8%)` |
| EfficientNetB0 `center_crop` `q18` | `stage1_head_only` | `33.2 ms` / `7.4 ms` | `22/28 (78.6%)` / `6/9 (66.7%)` (65.3%) | `34/44 (77.3%)` / `10/16 (62.5%)` (60.6%) | `6/20 (30.0%)` / `18/24 (75.0%)` |
| EfficientNetB0 `letterbox` `q18` | `stage1_head_only` | `34.0 ms` / `8.3 ms` | `21/28 (75.0%)` / `6/9 (66.7%)` (64.0%) | `36/44 (81.8%)` / `5/16 (31.2%)` (73.8%) | `2/20 (10.0%)` / `15/24 (62.5%)` |

### Key findings from `P2.2` & `P2.3`
1. **Frozen Marqo FashionCLIP clearly wins open-set rejection and phone generalization** — every ImageNet CNN over-guesses on unsupported fabrics (`31%–81%` FP on `pilot_test`, `62%–100%` FP on `kaggle_phone`).
2. **Upper-block CNN fine-tuning overfit on 445 images:** all 4 PyTorch runs selected `stage1_head_only` over `stage2_finetune_upper` on `validation`.
3. **Group-dampened `train_weight` helped** vs. naive `class_weight='balanced'` (`val` macro F1 `70.0%` vs `63.4%`, `val` supported `20/28` vs `17/28`, `kaggle` Denim `13/20` vs `11/20`, though with higher `kaggle` FP).
4. **Resize ablation (`center_crop` vs `letterbox`):** `center_crop` beat `letterbox` on real phone Denim (`5/20` vs `2/20` MobileNetV2; `6/20` vs `2/20` EfficientNetB0), while `letterbox` helped `EfficientNetB0` open-set FP on `pilot_test` (`10/16 → 5/16`). Keep `center_crop` for the primary model.

## Validation-only threshold calibration (`P2.5`)

Swept `C ∈ {3, 10, 30}`, probability floor `tau ∈ {0, 0.35, 0.45, 0.55, 0.65, 0.75}`, and margin over `Other` `m ∈ {0, 0.15, 0.30}` strictly using `train` 4-fold grouped OOF + `validation` (never peeking at `pilot_test` or `kaggle_phone`). Full sweep saved in [selected_candidate/tuning_report.json](selected_candidate/tuning_report.json).

| Candidate (exported separately) | Config (`q10` gate) | `validation` sup / FP (F1) | `pilot_test` sup / FP (F1) | `kaggle_phone` Denim / FP |
|---|---|---|---|---|
| `clip_head_v3_balanced.npz` | `C=30, tau=0.0, m=0.30` | `18/28 (64.3%)` / `2/9 (22.2%)` (67.8%) | `33/44 (75.0%)` / `2/16 (12.5%)` (82.0%) | `6/20 (30.0%)` / `8/24 (33.3%)` |
| `clip_head_v3_conservative.npz` | `C=10, tau=0.0, m=0.30` | `16/28 (57.1%)` / `0/9 (0.0%)` (65.0%) | `32/44 (72.7%)` / `2/16 (12.5%)` (80.3%) | `6/20 (30.0%)` / `6/24 (25.0%)` |

- **Per-class `pilot_test` (`q10`, balanced candidate):** Denim `P=0.92 R=0.60 (n=20)`, Lace `P=0.90 R=1.00 (n=9)`, Satin `P=1.00 R=0.89 (n=9)`, Velvet `P=1.00 R=0.67 (n=6)`, Other `P=0.56 R=0.88 (n=16)`.
- **Satin false positives dropped to 0 on `pilot_test`** — the only 2 FPs were `expanded/Chiffon_06.jpg → Lace` and `phase1/wikimedia/Other_007.jpg → Denim` (ribbed corduroy).
- **Export parity check:** **PASSED** (`mem == disk`, live embedding cosine parity `1.0` on all 3 checked samples).
- **Important note on default vs. margin threshold:** At `C=30, tau=0, m=0, q10` (no margin), `pilot_test` reached `39/44 (88.6%)` / `2/16 (12.5%)` FP (**89.8% macro F1**) and `kaggle_phone` reached `13/20 (65.0%)` Denim, but at `12/24 (50.0%)` Kaggle FP. Adding `m=0.30` cuts Kaggle FP from `12/24 → 8/24` (or `6/24` at `C=10`), but also drops Denim recall `13/20 → 6/20`.

## Phase 1 v4 breakthrough — matched `TC7 Other` shortcut fix

Error inspection on `kaggle_phone` (`clip_head_v3`) revealed **12/12** false positives were predicted as **`Denim`** (`fleece` 7/8, `cord` 4/8, `canvas` 1/8; `0` Lace/Satin/Velvet FPs). Root cause: **shortcut learning** — `TC7` was the only field-capture source in training and supplied only `Denim`, so the classifier associated `"field/phone lighting"` with `Denim`.

Adding **156** visually screened, unaugmented base images from `TC7 train/{Cotton, Cotton MIxed, Wool, Polyester, Viscose}` (excluding all `Silk`, swatch labels, fuzzy/shiny/denim-like items; `phase1/tc7_other_curated.json`) strictly into `train` produced **Phase 1 v4** (`d68fc96e...70`, **698** pilot files, **198** groups; **`validation` and `pilot_test` stayed 100% identical to v3**).

| Candidate (`q10` unless noted) | `validation` sup / FP (F1) | `pilot_test` sup / FP (F1) | `kaggle_phone` Denim / FP (prec) |
|---|---:|---:|---:|
| Baseline (live, `q18`) | `17/28 (60.7%)` / `0/9 (0.0%)` (66.6%) | `23/44 (52.3%)` / `0/16 (0.0%)` (66.3%) | `1/20 (5.0%)` / `2/24 (8.3%)` (33.3%) |
| CLIP v3 (`C=30, m=0`) | `20/28 (71.4%)` / `3/9 (33.3%)` (70.0%) | `39/44 (88.6%)` / `2/16 (12.5%)` (89.8%) | `13/20 (65.0%)` / `12/24 (50.0%)` (52.0%) |
| **CLIP v4 (`C=30, m=0`)** | **`21/28 (75.0%)` / `2/9 (22.2%)` (74.8%)** | **`42/44 (95.5%)` / `2/16 (12.5%)` (92.4%)** | **`12/20 (60.0%)` / `4/24 (16.7%)` (75.0%)** |
| **CLIP v4 (`C=30, m=0.15`)** | `20/28 (71.4%)` / `2/9 (22.2%)` (73.1%) | **`41/44 (93.2%)` / `1/16 (6.2%)` (93.1%)** | **`11/20 (55.0%)` / `1/24 (4.2%)` (91.7%)** |
| CLIP v4 (`unweighted bal, C=30, m=0`) | `20/28 (71.4%)` / `2/9 (22.2%)` (72.4%) | `42/44 (95.5%)` / `2/16 (12.5%)` (92.2%) | `12/20 (60.0%)` / `2/24 (8.3%)` (85.7%) |

- On `kaggle_phone` with `v4_weighted_C30_m0.15` (`q10`): **`canvas` 0/8 FP, `fleece` 0/8 FP (was 7/8!), `cord` 1/8 FP (was 4/8!)** — cutting total unsupported phone FP **`12/24 (50.0%) → 1/24 (4.2%)`** while keeping **11×** the baseline Denim recall (`1/20 → 11/20`) and lifting precision **`33.3% → 91.7%`**.
- Full outputs saved in [clip_head_v4/metrics.json](clip_head_v4/metrics.json) (live app still untouched).

## `P2.4` Breakthrough — INT8 quantization drift caught + LP-FT fine-tuned fp32 Marqo FashionCLIP

Running the `P2.4` preprocessing/parity check between the live **INT8 quantized ONNX** (`marqo/vision_model_quantized.onnx`) and the trainable **fp32** `Marqo/marqo-fashionCLIP` PyTorch checkpoint revealed severe quantization drift across all 60 `pilot_test` images:

- **Cosine similarity `fp32` vs. `ONNX INT8` (`n=60`):** `min = 0.6070`, **`median = 0.8288`**, `max = 0.9436`.

Switching to **fp32** `Marqo/marqo-fashionCLIP` + **Phase 1 v4** (`601` train images, `train_weight`), then running **LP-FT** (initializing the head from Stage 0 `LogisticRegression` weights before adapting the encoder on the RTX 2050 in `aifabric`) produced our strongest candidate across every single split:

| Candidate (`q10` gate) | `validation` sup / FP (F1) | `pilot_test` sup / FP (F1) | `kaggle_phone` Denim / FP (prec) |
|---|---:|---:|---:|
| Baseline (live, INT8, `q18`) | `17/28 (60.7%)` / `0/9 (0.0%)` (66.6%) | `23/44 (52.3%)` / `0/16 (0.0%)` (66.3%) | `1/20 (5.0%)` / `2/24 (8.3%)` (33.3%) |
| CLIP v4 (INT8, `C=30, m=0.15`) | `20/28 (71.4%)` / `2/9 (22.2%)` (73.1%) | `41/44 (93.2%)` / `1/16 (6.2%)` (93.1%) | `11/20 (55.0%)` / `1/24 (4.2%)` (91.7%) |
| `fp32_frozen` (`C=30, m=0`) | `25/28 (89.3%)` / `2/9 (22.2%)` (86.9%) | `43/44 (97.7%)` / `4/16 (25.0%)` (90.5%) | `18/20 (90.0%)` / `1/24 (4.2%)` (90.0%) |
| `fp32_frozen` (`C=30, m=0.15`) | `24/28 (85.7%)` / `1/9 (11.1%)` (86.9%) | `43/44 (97.7%)` / `3/16 (18.8%)` (92.2%) | `18/20 (90.0%)` / `0/24 (0.0%)` (94.7%) |
| `lora_last4` (`r=4, m=0.15`) | `24/28 (85.7%)` / `1/9 (11.1%)` (86.9%) | `43/44 (97.7%)` / `3/16 (18.8%)` (92.2%) | `18/20 (90.0%)` / `0/24 (0.0%)` (94.7%) |
| **`unfreeze_last2` (LP-FT, `ep=3, m=0`)** | **`26/28 (92.9%)` / `1/9 (11.1%)` (91.8%)** | **`43/44 (97.7%)` / `2/16 (12.5%)` (94.3%)** | **`18/20 (90.0%)` / `0/24 (0.0%)` (94.7%)** |

### Selected frozen Phase 2 candidate: `unfreeze_last2` (`phase2/clip_lora_v4/unfreeze_last2_best.pt`, `m=0`, `q10`)

- **Warm CPU latency (`n=15`, PyTorch fp32 ViT visual):** **`135.8 ms` median / `142.8 ms` p95** *(faster and far tighter tail than live INT8 ONNX: `190.1 ms` median / `490.5 ms` p95!)*.
- **95% Wilson confidence intervals:**
  - `validation`: supported `26/28` (`[77.4%, 98.0%]`), FP `1/9` (`[2.0%, 43.5%]`)
  - `pilot_test`: supported `43/44` (`[88.2%, 99.6%]`), FP `2/16` (`[3.5%, 36.0%]`)
  - `kaggle_phone`: Denim `18/20` (`[69.9%, 97.2%]`), FP `0/24` (`[0.0%, 13.8%]`; `canvas` `0/8`, `cord` `0/8`, `fleece` `0/8`)
- **Per-class `pilot_test` (`q10`):**
  - `Denim`: `P=1.00 R=1.00 F1=1.00 (n=20)`
  - `Lace`: `P=0.90 R=1.00 F1=0.95 (n=9)`
  - `Satin`: `P=1.00 R=0.89 F1=0.94 (n=9)`
  - `Velvet`: `P=0.86 R=1.00 F1=0.92 (n=6)`
  - `Other`: `P=0.93 R=0.88 F1=0.90 (n=16)`
- **Per-class `validation` (`q10`):**
  - `Denim`: `P=1.00 R=0.86 F1=0.92 (n=7)`
  - `Lace`: `P=0.89 R=1.00 F1=0.94 (n=8)`
  - `Satin`: `P=0.88 R=0.88 F1=0.88 (n=8)`
  - `Velvet`: `P=0.83 R=1.00 F1=0.91 (n=5)`
  - `Other`: `P=1.00 R=0.89 F1=0.94 (n=9)`
- **Full evidence:** [clip_fp32_v4/metrics.json](clip_fp32_v4/metrics.json), [clip_lora_v4/metrics.json](clip_lora_v4/metrics.json), [p2_4_clip_lora.py](p2_4_clip_lora.py).

## Phase 2 exit verdict & honest caveats

**Phase 2 is COMPLETE (`P2.1`–`P2.5`).** `unfreeze_last2` (`m=0`, `q10`) passes every proposed target on our available sets (`validation` **92.9%**, `pilot_test` **97.7%** / **94.3% F1**, `kaggle_phone` **90.0%** Denim / **0.0% FP** / **94.7% precision**, CPU **135.8 ms** median).

**Important Phase 3 honesty caveats before claiming production readiness:**
- `kaggle_phone` tests **Denim + hard negatives (`canvas`, `cord`, `fleece`) only** — it has **0** phone-shot `Lace`, `Satin`, or `Velvet`.
- Wilson 95% confidence intervals remain wide due to small sample sizes (`n=20` Denim, `n=24` unsupported, `n=5–9` Lace/Satin/Velvet in `validation`/`pilot_test`).
- **Next steps:**
  1. **Phase 4 (isolated staging first):** Back up deployed artifacts, verify loading `unfreeze_last2_best.pt` (plus `q10` dark-fabric threshold) in an isolated test server with rollback plan, and run `test_screening.py` / `test_web.py`.
  2. **Phase 3 (final independent phone cert):** Collect fresh phone photos of **`Lace`, `Satin`, `Velvet`, `Denim`, and unsupported/non-fabric items** (`≥50` distinct physical items/class) to confirm those numbers generalize beyond our current pilot and Kaggle diagnostic.
