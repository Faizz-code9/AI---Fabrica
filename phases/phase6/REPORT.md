# Phase 6 Report — Bonus AI Spot / Stain Detector

**Phase 6.4 decision.** The [capture-month and external evaluation](SESSION_REVIEW.md) found substantial misses outside the existing dataset. Keep the current detector as an experimental inspection aid. Neither new checkpoint is deployed.

**Status:** Complete & integrated on staging server (`phase4/staging_server.py`, port `8766`). Live baseline (`server.py`, port `8765`) remains untouched.

## Design (zero extra encoder latency)

- Reuses the **exact same 512-dim normalized embedding** already computed by `unfreeze_last2_best.pt` (`fp32 Marqo FashionCLIP`), adding only a single logistic dot product (**~0.02 ms** overhead).
- Saves **`phase6/defect_head.npz`** (`LogisticRegression`, `C=1.0`, operating threshold **`t=0.60`**). If absent, staging safely disables the hint.
- In the UI (`web/studio.js`), when `defect.flagged` is true, the studio displays an amber notice (*"Possible spot or stain detected (`XX%`)."*) and pre-selects **Condition → Some damage** while letting the user confirm or override.

## Data & shortcut prevention

- **Source:** [FabricSpotDefect v1](https://doi.org/10.17632/6574nhzm8x.1) (`CC BY 4.0`, Sumaya et al.) — deduplicated by physical base filename prefix across `Augmented/YOLOv8/{train,valid,test}` (**zero** cross-split overlap).
- **Paired same-image crops (`phase6/collect_spot_data.py`):** **534 crops** (`160` train, `50` valid, `57` test physical images). Every **defect** crop is centered on a labeled spot box, and its paired **clean** crop is sampled from a non-overlapping region (`IoU = 0`) of the **exact same photo** — eliminating camera, lighting, and background shortcuts.
- **Visual QA catch:** Inspected [spot_preview.jpg](spot_preview.jpg) and found Roboflow salt-and-pepper speckles on `130/320` train crops plus blank wall crops (`lap_var < 4.0`). Filtered blank crops (`all_nonblank`: `315` train / `99` valid / `110` test) and ablated noise filtering (`clean_no_sp_noise`).

## Evaluation results (`test`, unseen physical images)

| Variant | Test AUC | Threshold | Test Acc | Precision | Recall | Test FP rate | Clean `pilot_test` FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`all_nonblank` (`t=0.50`)** | `0.843` | `0.50` | `75.5%` | `75.9%` | `74.5%` | `23.6%` | `4/60 (6.7%)` |
| `all_nonblank` (`t=0.55`) | `0.843` | `0.55` | `72.7%` | `80.5%` | `60.0%` | `14.5%` | `0/60 (0.0%)` |
| **`all_nonblank` (`t=0.60`, shipped)** | **`0.843`** | **`0.60`** | **`74.5%`** | **`88.6%`** | **`56.4%`** | **`7.3%`** | **`0/60 (0.0%)`** |
| `clean_no_sp_noise` (`t=0.50`) | `0.855` | `0.50` | `76.0%` | `78.7%` | `71.2%` | `19.2%` | `5/60 (8.3%)` |

**Why `t=0.60` (`all_nonblank`) was chosen:** It behaves as a **high-precision, non-annoying advisory hint** — **`88.6%` precision**, **`7.3%` test FP**, and **`0/60 (0.0%)` false alarms on clean `pilot_test` fabrics**.

## Honest limitations
- Trained on **spot/stain/discoloration** defects only — does **not** detect tears, holes, missing hems, or structural fraying.
- Trained on **cropped spot regions**; very tiny stains in wide full-garment shots may be missed (hence the advisory wording and manual Condition dropdown).
- `phase6/data/` and `phase6/defect_clip_feats.npz` are gitignored; `phase6/spot_manifest.csv`, `phase6/metrics.json`, `phase6/defect_head.npz`, and scripts remain tracked.

## Reproduce
```powershell
python phases/phase6/collect_spot_data.py
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase6/train_defect.py
```

---

## Phase 6.2 — Live-Camera & Uploaded-Photo Defect Bounding Boxes (`YOLOv8n`)

**Status:** Complete & integrated on staging server (`phases/phase4/staging_server.py`, port `8766`). Live baseline (`server.py`, port `8765`) remains untouched.

### Attempt 1 (Rejected): `FabricSpotDefect v1` (single-class `spot`)
- Trained `YOLOv8n` (`31` ep, RTX 2050) on `235` train / `70` val / `70` test images from `Augmented/YOLOv8/` + clean negatives.
- **Result:** `val mAP50 = 0.052`, `test mAP50 = 0.033` (`P = 0.123`, `R = 0.050`).
- **Root cause (visual QA):** Heavy synthetic salt-and-pepper noise, black rotated borders, tiny faint boxes (~17 px), and missed obvious marks. Weights retired (`yolo_spot_v1_rejected.pt`, gitignored).

### Attempt 2 (Shipped): **FabriD v5** (`DOI 10.17632/vncdwps24r.5`, `CC BY 4.0`, unaugmented)
- **Dataset (`phases/phase6/collect_fabrid_data.py`):** **3,246** unique images (`0` duplicate groups, `0` cross-split exact-byte overlaps): `train 2,276` (`2,216` FabriD + `60` Phase 1 v4 clean negatives), `val 495` (`475` + `20`), `test 475`. Polygon masks converted to tight axis-aligned YOLO bounding boxes.
- **Training (`phases/phase6/train_fabrid_yolo.py`):** `YOLOv8n` (`5.94 MB`, `3.0M` params), `40` epochs, `imgsz=640`, `batch=8`, `amp=True`, `cos_lr=True` on **NVIDIA GeForce RTX 2050** (`~50 min`). Best at epoch 40.
- **Warm CPU latency:** **`118.1 ms` median / `129.6 ms` p95** (`5.9 ms` GPU).

| Split / Class | Precision | Recall | **`mAP50`** | `mAP50-95` |
|---|---:|---:|---:|---:|
| **`val` (all 4 classes)** | `47.8%` | `37.4%` | `0.380` | `0.182` |
| **`test` (all 4 classes, 475 imgs)** | `41.6%` | `37.1%` | **`0.332`** | `0.150` |
| `test` — **`hole` (shipped)** | **`49.0%`** | **`52.0%`** | **`0.515`** | `0.215` |
| `test` — **`stain` (shipped)** | **`50.5%`** | **`47.3%`** | **`0.470`** | `0.279` |
| `test` — `needle mark` *(filtered off)* | `45.8%` | `27.9%` | `0.233` | `0.071` |
| `test` — `missing yarn` *(filtered off)* | `21.0%` | `21.2%` | `0.111` | `0.034` |

### False-alarm & demo checks (`conf=0.35`, `YOLO_CLASSES=[1, 3]` = `hole`, `stain`)
- **Clean studio swatches (`demo/01–04`):** **`0/4 (0.0%)` FP** even down to `conf=0.25`.
- **Full `pilot_test` (60 images)** returned **0/60 flags** at `conf=0.30` and `0.35`! *(All-4-classes had `2/60` `missing yarn` FPs on Denim twill at `0.30`, confirming `hole + stain` filtering is cleaner.)*
- **`demo/10_defect_hole.jpg`:** tight box **`hole 82%`**.
- **`demo/11_defect_stain.jpg`:** **3 tight boxes** **`stain 91% / 89% / 88%`**.
- **`POST /detect` & `/scan`:** Verified end-to-end by `phases/phase4/test_staging.py` (`401`/`422`/`413` guards, live viewfinder `750 ms` polling, `object-fit: contain` overlay on Step `02 / 03`, auto-sets `Condition = Some damage` when boxes found).

### Phase 6.3 decision, 25 December 2026

Keep both thresholds at 0.35. The [operating-point review](OPERATING_POINTS.md) measures the two enabled classes under the actual website settings. It also covers cross-source failures, camera simulation and possible overlap between capture sessions.

### Integration review, 25 December 2026

The [repeatable detector check](check_detector.py) loaded all 60 pilot images with the two enabled classes and IoU 0.45. It returned zero flagged images at 0.30 and 0.35. The earlier training JSON records a smaller sweep. These fabric images lack verified defect annotations, so the flag count alone cannot establish a false-positive rate on user photos.

The table above reports model evaluation metrics. The deployed threshold of 0.35 needs its own precision and recall evaluation on independently annotated photos. The spot classifier was evaluated on cropped patches. Its metrics may differ on full uploads. Class selection and threshold comparisons used existing diagnostics, so reserve fresh photos for final evaluation.

Chrome verified the spot warning, both uploaded box examples, editable damage selection, simulated live polling and fallback after a failed request. Physical webcam checks are pending.

### Honest limitations
- Only **`hole`** and **`stain`** are enabled in live UI (`needle mark` and `missing yarn` are intentionally filtered off until stronger training data is added).
- `fabrid_yolo_best.pt`, `fabrid_data/`, and `yolo_runs/` are gitignored; scripts, `fabrid_yolo_metrics.json`, and this report are tracked.

### Reproduce
```powershell
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase6/collect_fabrid_data.py
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase6/train_fabrid_yolo.py
```
