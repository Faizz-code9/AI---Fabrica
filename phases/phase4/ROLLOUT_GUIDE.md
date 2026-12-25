# Phase 4 Staging, Rollout & Rollback Guide

## Status
- **Live server (`server.py`, port `8765`)**: **Unchanged** (original INT8 ONNX + `experiment/clip_head.npz`).
- **Verified backup (`phases/phase4/backup/`)**: SHA-256 recorded for `server.py`, `screening.py`, `fashionclip.py`, and `clip_head.npz`.
- **Isolated staging server (`phases/phase4/staging_server.py`, port `8766`)**: Runs **`unfreeze_last2_best.pt`** (`fp32`, `q10` dark-fabric threshold) inside conda env `aifabric`, with completely isolated accounts DB (`phases/phase4/staging_data/`).

## Run staging side by side

```powershell
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/staging_server.py
```
Open `http://127.0.0.1:8766/` (health check: `http://127.0.0.1:8766/health`).

## Run automated verification

```powershell
# Original baseline unit tests (base env)
python test_screening.py

# Live-HTTP end-to-end staging tests (aifabric env, temporary database and random loopback port)
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/test_staging.py

# Include headless Chrome. Install Playwright locally or set PW_PATH to its module directory.
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/test_staging.py --browser
```

Staging uses the loop_staging_session cookie and a separate database under phases/phase4/staging_data/TextileLoopAI. Earlier staging versions could inherit the Windows live account location. Existing live accounts have not been copied. Use a separate staging account. The browser suite runs against temporary data with a simulated camera and requires the cached model files. Only staging enables the Satin review prompt via the X-Fabric-Review header.

## Rollback (if promoted later)

If you ever promote `phases/phase4/staging_server.py` to replace `server.py`, restore the original live state anytime with:

```powershell
Copy-Item phases/phase4/backup/server.py, phases/phase4/backup/screening.py, phases/phase4/backup/fashionclip.py . -Force
Copy-Item phases/phase4/backup/clip_head.npz experiment/clip_head.npz -Force
```

## Remaining manual QA items (before final presentation/demo)

Use the [practical checklist](PRACTICAL_QA.md) for the device and sewing trials. The live and staging servers share the web directory. Backend backups alone do not restore frontend changes.
- Test live webcam capture on `http://127.0.0.1:8766/` with real scraps under normal indoor light.
- Physically test 2–3 recommended sewing guides (fit, seam allowance, time estimate) and log notes.
- Collect ≥50 distinct phone items per supported style plus 100 unsupported examples to close the Phase 3 confidence-interval gap.
- Fix GitHub `403` credentials and push local commits (`git push -u origin main`).
