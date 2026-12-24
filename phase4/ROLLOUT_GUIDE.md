# Phase 4 Staging, Rollout & Rollback Guide

## Status
- **Live server (`server.py`, port `8765`)**: **Unchanged** (original INT8 ONNX + `experiment/clip_head.npz`).
- **Verified backup (`phase4/backup/`)**: SHA-256 recorded for `server.py`, `screening.py`, `fashionclip.py`, and `clip_head.npz`.
- **Isolated staging server (`phase4/staging_server.py`, port `8766`)**: Runs **`unfreeze_last2_best.pt`** (`fp32`, `q10` dark-fabric threshold) inside conda env `aifabric`, with completely isolated accounts DB (`phase4/staging_data/`).

## Run staging side-by-side (zero risk to live app)

```powershell
C:\Users\acer\miniconda3\envs\aifabric\python.exe phase4/staging_server.py
```
Open `http://127.0.0.1:8766/` (health check: `http://127.0.0.1:8766/health`).

## Run automated verification

```powershell
# Original baseline unit tests (base env)
python test_screening.py

# Live-HTTP end-to-end staging tests (aifabric env, temp LOCALAPPDATA)
C:\Users\acer\miniconda3\envs\aifabric\python.exe phase4/test_staging.py
```

## Rollback (if promoted later)

If you ever promote `phase4/staging_server.py` to replace `server.py`, restore the original live state anytime with:

```powershell
Copy-Item phase4/backup/server.py, phase4/backup/screening.py, phase4/backup/fashionclip.py . -Force
Copy-Item phase4/backup/clip_head.npz experiment/clip_head.npz -Force
```

## Remaining manual QA items (before final presentation/demo)
- Test live webcam capture on `http://127.0.0.1:8766/` with real scraps under normal indoor light.
- Physically test 2–3 recommended sewing guides (fit, seam allowance, time estimate) and log notes.
- Collect ≥50 real phone photos per class (`Lace`, `Satin`, `Velvet`, `Denim`, unsupported) to close the Phase 3 confidence-interval gap.
- Fix GitHub `403` credentials and push local commits (`git push -u origin main`).
