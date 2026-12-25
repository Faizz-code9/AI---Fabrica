# Final Presentation Slide Updates (Supplement to 15-Slide Pilot Deck)

The verified 15-slide pilot deck ([Textile_Loop_AI_Pilot.pptx](Textile_Loop_AI_Pilot.pptx)) passes `phases/phase5/check_demo.py` and covers Phases 1–5. Add or mention these **3 concise updates** during your final walkthrough (paste into PowerPoint manually — `python-pptx` is not installed in the local envs):

## Update A · Second Galaxy A34 Phone Check (`phases/phase3/PHONE_CHECK.md`)
- Screened **26** fresh Galaxy A34 photos (`8` Denim, `7` Corduroy, `11` Canvas/Fleece; `0` Lace/Satin/Velvet in source).
- **Overall correct (incl. rejections):** **`23/26`** (`v4`) vs. **`18/26`** (baseline).
- **Denim recognized:** **`7/8`** (`v4`) vs. **`2/8`** (baseline).
- **Unsupported false alarms:** **`2/18` (`11.1%`)** for both — both Corduroy called Denim (above 10% release goal).
- **Takeaway:** Big Denim improvement, still needs independent `Lace`/`Satin`/`Velvet` phone close-ups.

## Update B · Core Workflow Alignment & Style Review (`docs/CORE_FEATURES.md`, `phases/phase3/STYLE_REVIEW.md`)
- Retained **`v4`** after 4 alternative trials (Chiffon check, blend, two-view) all scored `23–25/28` vs. `v4` **`26/28`** on validation.
- Added manual visual/tactile style cues, live fitting-project count, per-project helpfulness votes, and **3 printable A4 paper patterns** ([paper_trials.html](../phase4/paper_trials.html)).
- Independent unscored phone reserve grew to **`13/300`** (`1` Denim, `3` Lace, `9` Other, `0` Satin, `0` Velvet).

## Update C · Optional Bonus — Phase 6 Experimental Defect Hints (`phases/phase6/REPORT.md`)
- **Phase 6.1 (Spot/Stain hint):** Reuses the same 512-dim fp32 CLIP vector (`~0.02 ms` extra) — Test **`0.843 AUC`**, **`88.6%` precision**, **`0/60` clean `pilot_test` FP**.
- **Phase 6.2 (`YOLOv8n` live `hole` + `stain` boxes):** Clean FabriD v5 (`3,246` unique images, `5.94 MB`, `118 ms` CPU) — Test **`mAP50`: `hole 0.515`, `stain 0.470`**, **`0/60` clean `pilot_test` FP**.
- **Visual proof:** Show [demo/10_defect_hole.jpg](../../demo/10_defect_hole.jpg) (`hole 82%`) and [demo/11_defect_stain.jpg](../../demo/11_defect_stain.jpg) (`stain 91/89/88%`).
- **Caveat:** Advisory only — external cross-dataset checks missed many defects (`13/47` image-level hits), so users still inspect fabric manually.
