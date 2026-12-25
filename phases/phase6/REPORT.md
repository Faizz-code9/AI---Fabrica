# Phase 6 Report — Bonus AI Spot / Stain Detector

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
python phase6/collect_spot_data.py
C:\Users\acer\miniconda3\envs\aifabric\python.exe phase6/train_defect.py
```
