# Phase 6.4 · Testing on separate capture months

25 December 2026 · [First trial](session_results.json) · [Stain localization](stain_box_results.json) · [Validation comparison](session_validation.json)

**Keep the existing detector experimental.** The first candidate missed all 47 external photos labelled with defects. The staging detector also missed most of them. Neither set of results supports automatic clearance of fabric as undamaged.

## Split and training

The previous [capture audit](OPERATING_POINTS.md) found nearby training timestamps for 434 of 438 timestamped test files. This experiment pooled the existing [FabriD v5](https://doi.org/10.17632/vncdwps24r.5) images and assigned entire months to one split. It excluded 622 files without a matching timestamp, including the additional background files. The 2,624 included images have unique SHA-256 hashes. Filename dates are a proxy for sessions. A physical piece could appear in several months.

| Split | Capture months in 2026 | Photos | Role |
|---|---|---:|---|
| Training | July and August | 1,753 | 547 target-positive photos and 1,206 without labelled holes or stains |
| Validation | November | 217 | Checkpoint selection and comparison |
| Test | May | 654 | First candidate only |

Both runs started with generic YOLOv8n weights and froze the first ten layers. Class 0 is hole and class 1 is stain. Needle marks and missing yarn were ignored as targets. This does not make the remaining backgrounds free of other defects. Both trials used seed 606, batch size 12 and the local RTX 2050.

- The first trial trained at 416 pixels for five epochs. At the website's 640-pixel inference size and 0.35 confidence threshold it localized 0/176 holes and 4/432 stains in the May split at IoU 0.50. The existing detector had already trained on some May files, so these numbers do not support a direct comparison with it.
- The follow-up trained at 512 pixels for ten epochs on all 547 target-positive training photos and 200 randomly selected backgrounds. The sample, duration and resolution changed together, so no single change can explain the outcome. The follow-up used November for validation. Its frozen checkpoint was also checked on the same external diagnostic photos.

| November validation at 640 pixels and confidence 0.35 | Holes matched | Stains matched | Incorrect boxes | Mean class F1 |
|---|---:|---:|---:|---:|
| Five epochs | 0/13 | 3/66 | 0 | 0.043 |
| Ten epochs | 3/13 | 5/66 | 3 | 0.245 |

Both runs left the 162 validation images without labelled targets unflagged. The follow-up still missed 71 of 79 annotated defects. The small number of holes makes hole recall particularly uncertain.

## External photo checks

The evaluation used raw hole photos from [Ranathunga's fabric defect dataset](https://www.kaggle.com/datasets/rmshashi/fabric-defect-dataset) and stain and defect-free photos from [Pathirana's fabric stain dataset](https://www.kaggle.com/datasets/priemshpathirana/fabric-stain-dataset). Six files at the start of each quarter of each archive category gave 72 photos. One repeated hole file was excluded. None of the remaining files matched a FabriD image by exact hash. Adjacent captures can still show the same item. The sample is small and its class distribution is artificial.

| Photo category | Existing detector | Five epochs | Ten epochs |
|---|---:|---:|---:|
| Hole warning on a hole photo | 5/23 | 0/23 | 1/23 |
| Stain warning on a stain photo | 8/24 | 0/24 | 0/24 |
| Any warning on a defect-free photo | 0/24 | 0/24 | 0/24 |

These are image-level checks of YOLO alone. They exclude the separate spot classifier. In a second check using the original stain annotations, the existing detector placed six correct and three incorrect stain boxes, missing 37 of 43 annotations. Neither candidate produced stain boxes. The ten-epoch model incorrectly flagged a hole in one stain photo. No box accuracy is claimed for the hole photos. Inference used GPU batches with class-aware suppression at IoU 0.45. The website runs on CPU.

## Reproduce

Use the configured aifabric environment from the project root with the original local FabriD data and both YOLO checkpoints. The external collection script needs network access on its first run. Images, source paths, manifests and candidate weights remain local under `.runtime/phase64`. The scripts pin archive sizes and check ZIP integrity. Review archive changes before updating those sizes. The Kaggle images are for local evaluation only.

```powershell
python phases/phase6/collect_external.py
python phases/phase6/session_trial.py
python phases/phase6/focused_trial.py
python phases/phase6/check_sessions.py
python phases/phase6/compare_sessions.py --validation
python phases/phase6/compare_sessions.py
python phases/phase6/stain_boxes.py
```

The independent fabric-style phone reserve was excluded. For the next comparison, collect material identifiers, multiple cameras and verified negatives for each capture session. Preserve an unseen source for the final assessment. These 71 photos are now diagnostic examples.
