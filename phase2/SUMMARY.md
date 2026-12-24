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

## Phase 2 exit verdict & recommendation

**Do NOT promote to the live app yet.** Every candidate beats the live baseline on real-world Denim recall (`1/20 → 6/20–13/20`) and `pilot_test` accuracy (`52.3% → 72.7%–88.6%`), **but none meets the Phase 3 release bar** (`≥85%` supported accuracy, `≥80%` recall/class, `≤10%` unsupported FP on phone photos) — the **Kaggle phone false-positive rate (`25%–50%`)** confirms that frozen FashionCLIP embeddings + 445 pilot images still confuse phone-shot corduroy/canvas/fleece with Denim.

### Recommended next steps (user decision needed)
1. **Optional `P2.4`:** Install `open_clip_torch` (+ `peft` / `onnx`) into the isolated `aifabric` env to test **LoRA / top-block fine-tuning of Marqo FashionCLIP** on your RTX 2050 (4 GB VRAM) — specifically checking whether adapting the visual encoder separates phone-shot Denim from Corduroy/Fleece/Canvas.
2. **Or return to data expansion (`P1 v4`):** Add real phone photos of **hard negatives** (corduroy, fleece, canvas, twill) plus **Lace / Velvet / Satin** (`≥50` distinct physical items/class for Phase 3).
3. **Also ready to adopt in Phase 4:** Lowering the app's `quality()` dark-fabric threshold from **`18` → `10`** cleanly rescued dark Velvet with zero added FPs.
