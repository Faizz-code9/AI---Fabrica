# Textile Loop AI — Experiment & Work Tracker

One-line log of every completed and queued step for the final report and presentation.
Tags: **`[PLAN]`** = required by [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) · **`[ADDED]`** = extra improvement added during execution.

| # | Phase | Tag | Step / Experiment | Env | Key Evidence | Result / Status |
|---|---|---|---|---|---|---|
| 1 | Base | `[PLAN]` | Live baseline app + quantized Marqo FashionCLIP + 5-class logistic head (`experiment/clip_head.npz`) | `base` | [experiment/REPORT.md](experiment/REPORT.md) | Live (`77.2%` dev CV macro recall; `24/34` catalogue holdout, `13/15` unsupported withheld) |
| 2 | Base | `[PLAN]` | External Kaggle phone diagnostic (Galaxy A34, unknown licence — eval only) | `base` | [phone_test/kaggle/REPORT.md](phone_test/kaggle/REPORT.md) | **1/20** denim right, 19 withheld; **2/24** false denim on unsupported (3-view: `0/20`) |
| 3 | Base | `[PLAN]` | External Mendeley defect-only phone test (30 samples, CC BY 4.0) | `base` | [phone_test/mendeley/REPORT.md](phone_test/mendeley/REPORT.md) | `5/30` got suggestions; `4` textile photos hit non-fabric warning |
| 4 | P1.1 | `[PLAN]` | Source & licence register (FabNet, TC7, Flickr, Met, Kaggle, Spot, DTD, Wikimedia) | `base` | [phase1/source_register.csv](phase1/source_register.csv) | Complete (`0` NC/ND/unknown licences in pilot; `46` CC BY-SA noted) |
| 5 | P1.2 | `[PLAN]` | Pulled 526 Wikimedia Commons fabric photos with EXIF smartphone detection | `base` | [phase1_wikimedia.py](phase1_wikimedia.py), [phase1_wm_targeted.py](phase1_wm_targeted.py) | Complete (**79** kept: **30 phone-EXIF / 21 models**, **49 camera-EXIF**; Openverse 429) |
| 6 | P1.3 | `[PLAN]` | Visually screened all 24 Wikimedia contact sheets (`phase1/wm_sheets*`) | `base` | [phase1/wikimedia_curated.json](phase1/wikimedia_curated.json), [phase1/exclusions.csv](phase1/exclusions.csv) | Complete (`447` rejected: homonyms, far garments, wrong fabrics, props) |
| 7 | P1.4 | `[PLAN]` | SHA-256 + pHash (`d ≤ 6` / `d ≤ 10`) dedup & diagnostic overlap check | `base` | [phase1/overlap.csv](phase1/overlap.csv) | Complete (`0` cross-split or diagnostic leakage; `10` flagged pairs isolated) |
| 8 | P1.5 | `[PLAN]` | Group-aware split frozen (`v1 → v2 → v3`, seed `1024`) | `base` | [phase1/split_audit.md](phase1/split_audit.md) | Complete (`train` 445 / 67.9% grp, `val` 37 / 17.9%, `pilot_test` 60 / 14.1%; SHA `44e2909b...53`) |
| 9 | P1.6 | `[PLAN]` | Dataset card & Phase 1 exit decision | `base` | [phase1/DATASET_CARD.md](phase1/DATASET_CARD.md) | Complete (`limited pilot` v3; gap to 300–500/class & ≥50 phone/class quantified) |
| 10 | P1+ | `[ADDED]` | Strict 23-column manifest schema (`image_id`, `near_dup_group`) + fixed `wm:unknown` groups | `base` | [build_phase1.py](build_phase1.py), [phase1_status.py](phase1_status.py) | Complete (`1,943` audited, `1,940` unique IDs, `156` disjoint groups) |
| 11 | P1+ | `[ADDED]` | Preprocessing audit flags (`color_mode`, `exif_orientation`, `aspect_ratio`, `app_quality_warning`) | `base` | [phase1/split_audit.md](phase1/split_audit.md) | Caught `1` grayscale, `1` corrupt EXIF `ori=0`, `5` strips `ar>2.2`, `6` dark `quality()` flags |
| 12 | P2.0 | `[ADDED]` | Dedicated `aifabric` conda env cloned from `rvce` (PyTorch `2.5.1+cu121`, RTX 2050 CUDA) | `aifabric` | `conda env list` | In progress (keeps `rvce` and `base` TensorFlow untouched) |
| 13 | P2.1 | `[PLAN]` | Snapshot live baseline model, preprocessing, thresholds, CPU latency & RAM | `base` | `phase2/baseline/` | Pending |
| 14 | P2.2 | `[PLAN]` | Frozen Marqo FashionCLIP + new 5-class head on Phase 1 v3 (`sample_weight=train_weight`) | `base` | `phase2/clip_head_v3/` | Pending |
| 15 | P2.3 | `[PLAN]` | MobileNetV2 & EfficientNetB0 head-first → upper-block fine-tuning on **RTX 2050 GPU** (PyTorch replaces TF CPU) | `aifabric` | `phase2/mobilenetv2/`, `phase2/efficientnet_b0/` | Pending |
| 16 | P2+ | `[ADDED]` | Defensive `ImageOps.exif_transpose(im).convert('RGB')` loader + `train_weight` weighting across all models | `base` / `aifabric` | `phase2/common.py` | Pending |
| 17 | P2+ | `[ADDED]` | Dual reporting: raw vs. `quality()`-gated + dark-fabric `gray.mean() < 18` threshold ablation | `base` / `aifabric` | `phase2/evaluate_p2.py` | Pending |
| 18 | P2+ | `[ADDED]` | Center-crop vs. pad/letterbox preprocessing check (handles `5` narrow strips) | `aifabric` | `phase2/aspect_ablation/` | Pending |
| 19 | P2+ | `[ADDED]` | Read-only Kaggle phone diagnostic (`1/20` denim baseline) + locked `pilot_test` single final run | `base` / `aifabric` | `phase2/SUMMARY.md` | Pending |
| 20 | P2.4 | `[PLAN]` | Partial Marqo FashionCLIP encoder / LoRA fine-tuning on RTX 2050 *(optional, after P2.2/P2.3)* | `aifabric` | `phase2/clip_ft/` | Deferred (requires user OK to install `open_clip_torch` / `onnx` / `peft`) |
| 21 | P2.5 | `[PLAN]` | Threshold tuning on `validation`, confusion matrices, candidate freeze (exported separately) | `base` / `aifabric` | `phase2/SUMMARY.md` | Pending |
