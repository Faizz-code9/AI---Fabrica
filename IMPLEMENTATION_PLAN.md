# Textile Loop AI implementation plan

## Resume here

**Current phase 1 · Complete (`limited pilot` v3 frozen, schema & preprocessing verified) · Ready for Phase 2 (`P2.1`).** The live app still uses the original trained classifier. No Phase 2 training has started yet.

1. Open this file and [phase1/DATASET_CARD.md](phase1/DATASET_CARD.md) at the start of each session. Run `python phase1_status.py --full` in the project folder (verified passing on **1,943** files).
2. **Phase 1 v3 summary:** All six tasks (`P1.1`–`P1.6`) are complete under the plan's **limited pilot** exit rule, with full manifest schema (`image_id`, `near_dup_group`, `color_mode`, `exif_orientation`, `aspect_ratio`, `app_quality_warning`). Pilot contains **542** audited files across **156** disjoint proxy groups (`train` 445 / 67.9% groups, `validation` 37 / 17.9%, `pilot_test` 60 / 14.1%), including **30 EXIF-verified smartphone photos** (21 models; all 5 classes represented in `train`) + **49 camera-EXIF photos** from Wikimedia Commons. Manifest SHA-256: `44e2909b029b63c3c74e80368c6c57fdc04b1ee06e72735b67377663a79d7853`.
3. **Quantified gap (why v3 is `limited pilot`, not production):** Below the 300–500 originals/class and ≥50 phone-eval items/class targets — especially `Velvet` (36 total, 2 phone-EXIF), `Satin` (57 total, 3 phone-EXIF), and `Lace` (53 total, 9 phone-EXIF). `pilot_test` has only 1 phone-EXIF file (`validation` has 9), so track phone recall on `validation` + the untouched Kaggle diagnostic during Phase 2. Phase 2 loaders **must** call `ImageOps.exif_transpose(im).convert('RGB')` (1 grayscale file, 1 corrupt EXIF `ori=0`, 5 aspect>2.2, 6 dark-fabric `quality()` flags documented in [phase1/split_audit.md](phase1/split_audit.md)).
4. **Next concrete task (`P2.1`):** Snapshot the active production model, preprocessing, label order, versions, seeds, operating thresholds, CPU latency, and memory into a fresh Phase 2 run directory — without modifying `server.py` or `experiment/clip_head.npz`.
5. At every stopping point update the checkpoint and decision log below. Record what ran, links to evidence, what failed and the next concrete task. If a later user decision changes the scope, update this plan first.

## Goal and scope

Help a person identify the visible style of a discarded fabric, confirm or correct it, and find a project feasible for the usable dimensions and condition. The primary success measure is correct suggestions on fresh, ordinary phone photos. Exact fibre percentages cannot be verified from a photo.

Keep four automatic styles for this iteration: denim, lace, satin and velvet. Other is a rejection category. A poor image should prompt a retry. The user can always select from ten styles manually. Preserve the current local HTML5, Tailwind, JavaScript and FastAPI app, accounts, history, bookmarks and 50 project guides. Defer additional UI features, deployment and new automatic categories until the classifier has been assessed. The original PPT is context. Document justified deviations.

## Baseline to beat

| Evidence | Observed result | Interpretation |
|---|---|---|
| [Training report](experiment/REPORT.md) | 127 development images, 77.2% grouped cross-validation macro recall | Frozen quantized Marqo FashionCLIP image features with a trained five-class logistic regression head. No encoder fine-tuning yet. |
| [Catalogue test](experiment/holdout_live.csv) | 24/34 supported photos correct, 13/15 unsupported withheld | Small, same-source screening result. Only three lace examples. |
| [Kaggle phone test](phone_test/kaggle/REPORT.md) | 1/20 denim correct, 19 withheld. Two incorrect denim suggestions among 24 unsupported images | Critical failure. Three views yielded 0/20. Keep single-view baseline for comparison. |
| [Mendeley phone test](phone_test/mendeley/REPORT.md) | 5/30 received suggestions | Defect annotations only. No fabric accuracy can be calculated. |
| [PPT review](PPT_REVIEW.md) | Earlier implementation and evaluation | Historical numbers predate the latest classifier. Use the reports above for the current baseline. |

These datasets have informed decisions. Keep holdout, both phone tests, evaluation and texture_check out of new training. Use them as historical diagnostics. Reserve a fresh independent test set before making model choices.

## Phase 1 · Build an auditable dataset

| ID | Work and acceptance check | Required evidence | State |
|---|---|---|---|
| P1.1 | Record source, version, URL, author, licence, permission for training and redistribution, capture method and label origin. Verify downloads decode and match available checksums. Quarantine unresolved permissions. | [phase1/source_register.csv](phase1/source_register.csv) (8 sources incl. Wikimedia) | Complete (pilot) |
| P1.2 | Find additional labelled real-world samples via Kaggle, research repositories and openly licensed contributors. Include multiple devices, lighting levels, colours, folds, wear, viewpoints, scale and backgrounds. Record missing combinations explicitly. | [phase1/coverage.csv](phase1/coverage.csv) (+79 Wikimedia: 30 phone-EXIF / 21 models, 49 camera-EXIF) | Complete (`limited pilot`; gap quantified) |
| P1.3 | Review the 127 previously used examples and new candidates. Inspect photos with their original descriptions. Exclude colour names such as denim blue, printed imitations, ambiguous multi-material photos and hidden backing layers. Review disagreements separately. | [phase1/manifest.csv](phase1/manifest.csv), [phase1/exclusions.csv](phase1/exclusions.csv), [phase1/wikimedia_curated.json](phase1/wikimedia_curated.json) (447 WM rejected) | Complete |
| P1.4 | Remove byte duplicates with SHA-256. Flag resized or cropped copies by perceptual similarity and review them. Group all views of a swatch, garment, product family or capture burst. Compare against all historic test sets. | [phase1/overlap.csv](phase1/overlap.csv) (0 leakage across splits/diagnostics) | Complete |
| P1.5 | Split by physical item or conservative family group, before augmentation. Start with 70/15/15 train, validation and test by group. Prioritize source-independent phone testing over exact ratios. Freeze a seeded, versioned manifest and keep final test labels out of tuning. | [phase1/split_audit.md](phase1/split_audit.md) (seed 1024, v2 SHA-256 verified) | Complete (limited pilot) |
| P1.6 | Document remaining bias and review phase exit conditions. Mark ready, limited pilot or blocked, with reasons. | [phase1/DATASET_CARD.md](phase1/DATASET_CARD.md) (`limited pilot`) | Complete |

**Manifest fields**: image ID, relative path, source ID, original ID, source label, reviewed label, review status, exclusion reason, licence status, capture type, device if known, group ID, SHA-256, near-duplicate group and split. Keep originals immutable. Record unknowns explicitly.

**Collection targets** are proposed planning goals. Aim for 300–500 diverse original photos per supported style, with multiple independent sources and a meaningful phone-photo component. Seek at least 50 distinct phone-photo items per style for final evaluation plus 100 unsupported examples across challenging fabrics and unrelated images. Count originals and physical items separately. Augmentation cannot increase either count. Include hard negatives such as corduroy, mesh, fleece, canvas and ordinary woven fabric. Avoid forcing uncertain samples into Other.

**Phase 1 exit** requires documented rights, reviewed labels, leakage checks, reproducible splits and coverage of every automatic style. If data fall short, quantify the gap and explicitly document a limited pilot or narrower scope before training. A limited pilot cannot support a general accuracy claim. Do not use generated project illustrations, app user uploads or unknown-licence Kaggle files for training.

## Phase 2 · Train candidates without disturbing the app

> **Environment update (2026-12-24):** Native Windows TensorFlow `2.22.1` cannot use the local **NVIDIA GeForce RTX 2050 (4 GB VRAM)** (`gpus: []`). Phase 2 keeps `base` untouched for the live app and baseline snapshots, and uses a dedicated **`aifabric`** conda env (cloned from `rvce`: Python `3.11.15`, `torch 2.5.1+cu121`, `torchvision 0.20.1+cu121`, `cuda=True`) for GPU fine-tuning. All runs log to [EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md) and write exclusively under `phase2/`.

- [ ] P2.1 Snapshot the active model, preprocessing, label order, versions, seeds and operating thresholds. Record CPU inference latency and memory. Use a new run directory per candidate (`phase2/baseline/`). The old `train_heads.py` overwrites `experiment/clip_head.npz` and uses the old split, so keep it untouched.
- [ ] P2.2 Compare the unchanged production baseline with a newly trained frozen-feature head on Phase 1 v3 using `sample_weight=train_weight` (group-dampened weights). Keep the original single-view preprocessing as a control. Log false suggestions and rejections separately (both raw and `quality()`-gated).
- [ ] P2.3 Compare MobileNetV2 and EfficientNetB0 using **`torchvision` on RTX 2050 GPU** (`aifabric` env). Train each head first. Then unfreeze only the upper blocks, lower the learning rate, use early stopping and retain the best validation checkpoint. Apply realistic lighting, blur, rotation and scale variation only to training images, with defensive `ImageOps.exif_transpose(im).convert('RGB')` loading.
- [ ] P2.4 Try partial FashionCLIP encoder / LoRA fine-tuning on RTX 2050 only after inspecting P2.2/P2.3 and confirming install of `open_clip_torch` (+ `peft`/`onnx`) into `aifabric`. Obtain compatible trainable weights and verify preprocessing parity. Keep a local CPU fallback and confirm before any paid compute or external data transfer.
- [ ] P2.5 Tune rejection thresholds (including dark-fabric `gray.mean() < 18` exposure cutoff and Satin false-positive margin) on `validation` data. Run center-crop vs. pad/letterbox check. Evaluate locked `pilot_test` once plus read-only Kaggle phone diagnostic. Export the selected candidate to a separate path and verify output parity.

**Phase 2 exit** requires a reproducible model comparison, saved checkpoints, validation confusion matrices and one frozen candidate. If no candidate improves the baseline, retain the active model and return to the data gaps.

## Phase 3 · Independent evaluation and release decision

Run the frozen baseline and selected candidate on identical untouched items. Track counts alongside percentages. Count a withheld result on a supported style as a missed recognition. Report separately the accuracy among displayed suggestions, the share receiving suggestions and the false suggestion rate on unsupported items. Report per-class precision, recall, macro F1, confusion matrix with a withheld column, device and lighting breakdowns, uncertainty intervals and CPU latency.

| Proposed release goal | Definition |
|---|---|
| At least 85% supported accuracy | Correct top choices divided by all supported phone examples |
| At least 80% recall per supported class | No weak class hidden by the average |
| At most 10% false suggestions on unsupported inputs | Unsupported items given a supported label divided by all unsupported items |
| Responsive local use | Compare median and 95th percentile warm latency on the same laptop against the baseline |

These are goals, not achieved results. Compare against the baseline at comparable coverage. Review uncertainty and class regressions before deployment. If the final test informs another round of tuning, retire it as a diagnostic and reserve a new test set.

## Phase 4 · Integration and project completion

- [ ] Back up deployed artifacts and test the candidate in an isolated instance. Verify input normalization, label order, unknown handling and rollback before switching versions.
- [ ] Run python test_screening.py and python test_web.py with Playwright configured. Test real camera capture, upload, retry, manual correction, dimension rotation, damaged areas, saved guides and account isolation. Keep test accounts separate.
- [ ] Run practical fit checks and sewing trials for recommended projects. Collect feedback on ease of use and recommendation suitability. Record failures and fixes.
- [ ] Update model documentation, dataset credits, limitations, architecture diagram, final report, PPT and demo using measured results. Keep previous results labelled by model version.

## Checkpoint and decision log

| Checkpoint | Decision and evidence | Resume action |
|---|---|---|
| Baseline | Existing app remains live. External denim performance makes phone data the priority. | Retain current model and diagnostic sets. |
| P1 start | A supplemental FabNet download was initiated before this planning checkpoint. No new candidates approved or trained. | Run python phase1_status.py, reconcile missing files, complete P1.1, then source independently labelled phone images under P1.2. |
| 2026-12-24 · P1 v1 pilot audit | Completed `phase1_status.py --full` verification (1,417 files audited; 463 pilot files across 97 proxy groups; 954 excluded; 0 group/SHA overlap; all 63 FabNet supplement files CRC-verified). Added [phase1/split_audit.md](phase1/split_audit.md) and [phase1/DATASET_CARD.md](phase1/DATASET_CARD.md) marking v1 as **limited pilot**. Identified 4 candidate dataset leads for P1.2 (`TextileNet`, `StitchingNet`, `fabric-classification-model`, Roboflow `fabricclassv2`) — all pending licence & provenance verification. Live app unchanged; training still paused. | Verify licences/overlap for P1.2 phone-photo candidates (especially Lace, Velvet, Satin, Denim), or explicitly approve a limited-pilot Phase 2 baseline run on v1. |
| 2026-12-24 · P1 v2 complete (`limited pilot`) | Added 526 openly licensed Wikimedia Commons candidates (`phase1_wikimedia.py`, `phase1_wm_targeted.py`; Openverse returned 429; FabNet had 0 unused Denim/Lace). Visually screened all 24 contact sheets (`phase1/wm_sheets/`, `phase1/wm_sheets_t2/`): kept **79** clean photos (**30 verified phone-EXIF across 21 models**, **49 camera-EXIF**), rejected **447** (homonyms, far garments, wrong fabrics, props). Rebuilt manifest v2 (`02b1549a...fa`): **1,943** audited, **542** pilot files, **152** disjoint proxy groups (`train` 442, `validation` 46, `pilot_test` 54), `0` leakage. `python phase1_status.py --full` passed. Phase 1 exited as **limited pilot**; live app untouched. | Start **P2.1** (snapshot active baseline & latency into an isolated run directory) or gather more phone photos (target ≥50/class for Phase 3 release eval). |
| 2026-12-24 · P1 v3 schema & preprocessing audit | Added `image_id`, `near_dup_group` (`nd_001`–`nd_010`), `color_mode`, `exif_orientation`, `aspect_ratio`, and `app_quality_warning` to [phase1/manifest.csv](phase1/manifest.csv); fixed broad `wm:unknown` groups (`152 → 156` groups; `train` 445 / 67.9%, `validation` 37 / 17.9%, `pilot_test` 60 / 14.1%); applied `ImageOps.exif_transpose()` for pHash/size checks without rewriting originals. Flagged 12 pilot preprocessing items (`non_RGB=1`, `exif_orient!=1=1`, `aspect>2.2=5`, `app_quality_warning=6`). Manifest v3 SHA-256: `44e2909b...53`. `python phase1_status.py --full` passed. | Proceed to **P2.1** (snapshot baseline & latency) with defensive `ImageOps.exif_transpose(im).convert('RGB')` loading in all Phase 2 scripts. |
| 2026-12-24 · P2 kickoff & GPU decision | Switched P2.3 from native Windows TF CPU (`gpus: []`) to PyTorch CUDA (`torch 2.5.1+cu121`, RTX 2050 4 GB VRAM) using dedicated `aifabric` conda env cloned from `rvce` (leaving `rvce` and `base` untouched). Added [EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md), `train_weight` weighting, dual raw vs. `quality()`-gated eval, dark-fabric threshold check, center-crop vs. pad check, locked `pilot_test`, and read-only Kaggle phone diagnostic. | Finish `aifabric` clone, then execute `P2.1` → `P2.2` → `P2.3` → `P2.5` (report before installing anything for `P2.4`). |

Add a dated row after each milestone or experiment. Include dataset version, files changed, test outcome, blocker and next task. Never replace a failed result with an optimistic target.
