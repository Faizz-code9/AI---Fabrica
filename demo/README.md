# Demo Showcase Images

Curated, verified photos to upload during a live demo of **Textile Loop AI** (`http://127.0.0.1:8766/studio`).

> **Note:** Raw image copies in this folder are gitignored for dataset licence compliance; only this guide is tracked.

| File | Feature to show | Expected result |
|---|---|---|
| `01_denim_swatch.jpg` | Clean Denim swatch | Rank 1 **Denim** |
| `02_lace_swatch.jpg` | Clean Lace swatch | Rank 1 **Lace** |
| `03_satin_swatch.jpg` | Clean Satin swatch | Rank 1 **Satin** + light-check hint |
| `04_velvet_swatch.jpg` | Clean Velvet swatch | Rank 1 **Velvet** |
| `05_velvet_dark_rescue.jpg` | Dark-fabric quality gate (`q10`) | Rescued & matched as **Velvet** |
| `06_denim_phone_real.jpg` | Real phone field capture | Rank 1 **Denim** |
| `07_other_corduroy_reject.jpg` | Unsupported fabric safety check | Rejected (*No clear match*) → choose manually |
| `08_other_fleece_reject.jpg` | Unsupported fabric safety check | Rejected (*No clear match*) → choose manually |
| `09_defect_stain_flagged.jpg` | Phase 6.1 AI stain hint (`defect_head.npz`) | Amber warning (*~66%*) + `Condition → Some damage` |
| `10_defect_hole.jpg` | Phase 6.2 `YOLOv8n` live bounding box | Red box **`hole 82%`** + amber warning + `Condition → Some damage` |
| `11_defect_stain.jpg` | Phase 6.2 `YOLOv8n` live bounding boxes | Red boxes **`stain 91%` / `89%` / `88%` / `65%`** + `Condition → Some damage` |
| `12_defect_missing_yarn.jpg` | FabriD missing yarn sample | Visual reference only *(class filtered off in live v2 — `mAP50=0.111`)* |
| `13_defect_needle_mark.jpg` | FabriD needle mark sample | Visual reference only *(class filtered off in live v2 — `mAP50=0.233`)* |

## Quick tip
- Start the staging server:
  ```powershell
  C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/staging_server.py
  ```
- Open `http://127.0.0.1:8766/studio` and press `Ctrl + Shift + R` after updates.
