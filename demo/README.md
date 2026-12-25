# Demo Showcase Images (38 Verified Photos)

Curated, **model-verified** photos to upload during a live demo of **Textile Loop AI** (`http://127.0.0.1:8766/studio` or your live tunnel URL).

> **Note:** Raw image copies in this folder are gitignored for dataset licence compliance; only this guide is tracked. Every photo below was verified to produce **0 false defect boxes** on clean items and crisp high-confidence boxes on defect items.

## 1. Original showcase set (`01–13`)

| File | Feature to show | Verified result |
|---|---|---|
| `01_denim_swatch.jpg` | Clean Denim swatch | Rank 1 **Denim** (`88%`) |
| `02_lace_swatch.jpg` | Clean Lace swatch | Rank 1 **Lace** (`99%`) |
| `03_satin_swatch.jpg` | Clean Satin swatch | Rank 1 **Satin** (`100%`) + light-check hint |
| `04_velvet_swatch.jpg` | Clean Velvet swatch | Rank 1 **Velvet** (`97%`) |
| `05_velvet_dark_rescue.jpg` | Dark-fabric quality gate (`q10`) | Rescued & matched as **Velvet** (`96%`) |
| `06_denim_phone_real.jpg` | Real phone field capture (Galaxy A34) | Rank 1 **Denim** (`79%`) |
| `07_other_corduroy_reject.jpg` | Unsupported fabric safety check | **Rejected** (*No clear match*) → choose manually |
| `08_other_fleece_reject.jpg` | Unsupported fabric safety check | **Rejected** (*No clear match*) → choose manually |
| `09_defect_stain_flagged.jpg` | Phase 6.1 AI stain hint (`defect_head.npz`) | Amber warning (*~66%*) + `Condition → Some damage` |
| `10_defect_hole.jpg` | Phase 6.2 `YOLOv8n` live bounding box | Red box **`hole 82%`** + `Condition → Some damage` |
| `11_defect_stain.jpg` | Phase 6.2 `YOLOv8n` live bounding boxes | Red boxes **`stain 91% / 89% / 88%`** + `Condition → Some damage` |
| `12_defect_missing_yarn.jpg` | FabriD missing yarn sample | Visual reference only *(filtered off in live v2)* |
| `13_defect_needle_mark.jpg` | FabriD needle mark sample | Visual reference only *(filtered off in live v2)* |

## 2. Extra verified swatches & unseen defect test photos (`14–28`)

| File | Source | Verified result |
|---|---|---|
| `14_denim_swatch_2.jpg` | Studio Denim | **Denim `93%`** |
| `15_denim_phone_2.jpg` | Real phone Denim (Kaggle) | **Denim `91%`** |
| `16_denim_phone_3.jpg` | Real phone Denim (Kaggle) | **Denim `87%`** |
| `17_lace_swatch_2.jpg` | Studio Lace | **Lace `99%`** |
| `18_lace_swatch_3.jpg` | Studio Lace | **Lace `99%`** |
| `19_satin_swatch_2.jpg` | Studio Satin | **Satin `100%`** |
| `20_satin_swatch_3.jpg` | Studio Satin | **Satin `98%`** |
| `21_velvet_swatch_2.jpg` | Studio Velvet | **Velvet `100%`** |
| `22_velvet_swatch_3.jpg` | Studio Velvet | **Velvet `86%`** |
| `23_other_canvas_reject_2.jpg` | Real phone Canvas (Kaggle) | **Rejected** (*unsupported fabric*) |
| `24_other_cotton_reject_2.jpg` | Cotton photo (`evaluation/`) | **Rejected** (*unsupported fabric*) |
| `25_defect_hole_2.jpg` | Unseen FabriD `test` | **`hole 97% / 73%`** (2 boxes) |
| `26_defect_hole_3.jpg` | Unseen FabriD `test` | **`hole 97%`** (1 box) |
| `27_defect_stain_2.jpg` | Unseen FabriD `test` | **`stain 97%`** (1 box) |
| `28_defect_stain_3.jpg` | Unseen FabriD `test` | **`stain 97% / 80%`** (2 boxes) |

## 3. Real smartphone EXIF photos (`29–38`, Wikimedia Commons)

| File | Camera (EXIF) & split | Verified result |
|---|---|---|
| `29_realphone_other_1.jpg` | HTC Android (`pilot_test`) | **Rejected** (*Other*) |
| `30_realphone_denim_1.jpg` | Apple iPhone 12 (`validation`) | **Denim `80%`** |
| `31_realphone_denim_2.jpg` | Google Pixel 10 Pro XL (`validation`) | **Denim `99%`** |
| `32_realphone_lace_1.jpg` | Apple iPhone XS (`validation`) | **Lace `92%`** |
| `33_realphone_lace_2.jpg` | Samsung Galaxy A15 (`validation`) | **Lace `99%`** |
| `34_realphone_satin_1.jpg` | Motorola Edge 40 Neo (`validation`) | **Satin `90%`** |
| `35_realphone_other_2.jpg` | Google Pixel 4a (`validation`) | **Rejected** (*Other*) |
| `36_realphone_velvet_1.jpg` | HUAWEI VTR-L29 (`train`) | **Velvet `78%`** |
| `37_realphone_velvet_2.jpg` | vivo V40e (`train`) | **Velvet `100%`** |
| `38_realphone_satin_2.jpg` | Samsung Galaxy S23 Ultra (`train`) | **Satin `97%`** |

## Quick tip
- Start the staging server:
  ```powershell
  C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/staging_server.py
  ```
- Open `http://127.0.0.1:8766/studio` and press `Ctrl + Shift + R` after updates.
