# Three-minute staging demo

Run from the project root in PowerShell on the configured machine. A fresh clone needs the local checkpoints, cached Marqo model, datasets and [demo photos](../../demo/README.md).

```powershell
$env:HF_HUB_OFFLINE = '1'
$python = "$HOME\miniconda3\envs\aifabric\python.exe"
python phases/phase5/check_demo.py
& $python phases/phase4/staging_server.py
```

Open http://127.0.0.1:8766/ and register a disposable staging account with a unique password of at least eight characters. Staging keeps separate accounts and history.

1. **First minute.** Select the Denim sample. Explain the relative scores, confirm Denim and enter 40 × 45 cm. Open the mug coaster, show the 13 × 13 cm cut, save the guide and download it.
2. **Second minute.** Upload `demo/10_defect_hole.jpg` and `demo/11_defect_stain.jpg` separately. Point out the boxes and the editable damage setting. Measure only intact material. A blank overlay cannot certify that a piece is clean. The simulated camera tests do not replace a real webcam trial.
3. **Third minute.** Select Satin manually and enter 24 × 6 cm. Show the rotated ribbon bookmark. Change the height to 2 cm to show scrap advice. Select the cleaning or repair option to pause cutting.

Sign out and stop the staging process with Ctrl+C. Use the [pilot slides](Textile_Loop_AI_Pilot.pptx) for the fabric walkthrough if models are unavailable. The slides predate defect detection.

## Verification and recovery

Run `python test_screening.py`, then `& $python phases/phase6/check_detector.py` and `& $python phases/phase4/test_staging.py --browser`. The browser test needs Chrome, Node and Playwright. Set `PW_PATH` to the Playwright module directory if necessary.

The [rollback guide](../phase4/ROLLOUT_GUIDE.md) covers the baseline backend. Both servers use the same web files. The local archive `.runtime/phase5/web-before.zip` was checked against all ten web files in commit `23d0cfc`. To inspect that earlier UI without changing the working tree, run `git archive --format=zip --output=web-review.zip 23d0cfc web` with a new output filename.
