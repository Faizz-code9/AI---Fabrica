# Textile Loop AI

Upcycling studio that identifies a fabric scrap's visible style (`Denim`, `Lace`, `Satin`, `Velvet`, or `Other` / manual among 10 styles), checks usable dimensions (with automatic 90° pattern rotation), and matches up to 50 sewing project guides.

## Quick start (upgraded `v4` model — recommended)

```powershell
# Start upgraded fp32 Marqo FashionCLIP v4 studio (port 8766)
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/staging_server.py
```
Open **http://127.0.0.1:8766/** *(isolated account database under `phases/phase4/staging_data/`, minimum 8-char password, shows relative confidence scores on top-3 chips + experimental spot warning and Phase 6.2 hole and stain boxes)*.

The original live baseline (`server.py`, INT8 ONNX, port `8765`) remains intact for comparison and rollback.

## Project structure

```text
.
├── server.py                  # Live baseline FastAPI server (port 8765, INT8 ONNX)
├── accounts.py                # Local SQLite auth & revocable scrypt sessions
├── catalog.py                 # 50 upcycling project guides (10 fabrics × 5)
├── fashionclip.py             # Baseline quantized Marqo FashionCLIP ONNX helper
├── screening.py               # Baseline quality gate & screening rules
├── predict.py                 # Core fabric metadata & recommendation logic
├── phase1_status.py           # Read-only Phase 1 v4 manifest & hash verifier
├── check_phone_reserve.py     # Independent phone reserve verifier
├── test_screening.py          # Baseline screening unit tests
├── test_web.py / test_ui.cjs  # Web / Playwright UI checks
│
├── phases/
│   ├── phase1/                # Dataset v4 manifest, audit, Dataset Card, sources
│   ├── phase2/                # Model comparisons, v4/v5 trials, selected checkpoint
│   ├── phase3/                # Paired eval report, blur stress test, phone reserve
│   ├── phase4/                # Upgraded fp32 staging server, backup, rollout & QA docs
│   ├── phase5/                # Final pilot report, check_demo.py & 15-slide PPTX deck
│   └── phase6/                # Bonus AI stain classifier (shipped) & YOLOv8n defect WIP
│
├── datasets/
│   ├── visual_pilot/          # Clean studio swatches (Denim, Lace, Satin, Velvet)
│   ├── holdout/               # 49-item catalogue comparison holdout
│   ├── evaluation/            # Historical fabric evaluation set
│   ├── expanded/              # 9-fabric expanded texture set
│   ├── texture_check/         # Early texture sanity check set
│   └── phone_test/            # Real phone field photos (Kaggle / Mendeley)
│
├── demo/                      # 13 curated showcase photos + demo/README.md cheat sheet
│
├── web/                       # Shared frontend (HTML5, Tailwind, JS, CSS, sprite sheets)
├── marqo/                     # Baseline quantized ONNX model & tokenizer
├── experiment/                # Baseline linear heads & historical holdout CSVs
├── scripts/
│   ├── collection/            # Data download, scraping, sampling & review sheet scripts
│   └── eval_legacy/           # Earlier baseline training & evaluation scripts
├── docs/
│   ├── history/               # Earlier MODEL.md, SCREENING.md, PPT_REVIEW.md, PREVIEWS.md
│   └── presentations/         # Original editable deck (pre-pilot)
├── legacy/                    # Archived non-commercial Keras CNN, fabnet index & logs
│
├── IMPLEMENTATION_PLAN.md     # Living roadmap, decisions & Phase 6 bonus features
└── EXPERIMENT_TRACKER.md      # One-line log of every step & experiment
```

*(A copy of `visual_pilot/` remains at the repo root solely so untouched live `server.py:51` stays SHA-identical to `phases/phase4/backup/server.py`.)*

## Key commands

```powershell
# Verify dataset v4 integrity (2,148 files, 0 leakage)
python phase1_status.py --full

# Verify backups, v4 weights, paired metrics, phone reserve & 15-slide PPTX
python phases/phase5/check_demo.py

# Baseline unit tests
python test_screening.py

# End-to-end live-HTTP staging tests (random loopback port, temp DB)
C:\Users\acer\miniconda3\envs\aifabric\python.exe phases/phase4/test_staging.py
```

## Key docs

The [original presentation checklist](docs/CORE_FEATURES.md) tracks core features and remaining user trials.

Start with the [three-minute demo](phases/phase5/DEMO.md) and [model card](phases/phase5/MODEL.md).

- **[demo/README.md](demo/README.md)** — Live demo photo guide (what to upload for each moment)
- **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** — Master roadmap & decision log
- **[EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md)** — One-line tracker for all 30+ steps
- **[phases/phase5/REPORT.md](phases/phase5/REPORT.md)** — Pilot summary report
- **[phases/phase5/Textile_Loop_AI_Pilot.pptx](phases/phase5/Textile_Loop_AI_Pilot.pptx)** — 15-slide presentation
- **[phases/phase4/ROLLOUT_GUIDE.md](phases/phase4/ROLLOUT_GUIDE.md)** — Staging, rollout & rollback
- **[phases/phase6/REPORT.md](phases/phase6/REPORT.md)** — Phase 6 bonus AI spot/stain detector report
