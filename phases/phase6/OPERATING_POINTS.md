# Phase 6.3 · Detector review

25 December 2026 · [Results](operating_points.json) · [Cross-source check](transfer_metrics.json)

**Keep 0.35 for both classes in staging.** Lowering the hole threshold to 0.25 improved average F1 but raised incorrect hole boxes from 12 to 25. No weights changed. The tool should remain an inspection aid.

## Fixed website settings

YOLOv8n ran on CPU at image size 640, with class-aware suppression at IoU 0.45. The evaluation retained the website's minimum box dimensions and limit of 12 boxes. Predictions were cached at 0.10 before filtering to each threshold. A prediction counts once when its overlap with an unmatched same-class label reaches IoU 0.50. These are box metrics. A missed label counts against recall even if another mark on the same image was found.

| FabriD test, 475 images | Correct boxes | Incorrect boxes | Missed labels | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Hole at 0.35 | 40 | 12 | 83 | 76.9% | 32.5% |
| Hole at 0.25 | 54 | 25 | 69 | 68.4% | 43.9% |
| Stain at 0.35 in both runs | 57 | 18 | 89 | 76.0% | 39.0% |

The earlier training report summarizes a different evaluation across four classes. Use this table for the current operating point. It covers the box detector alone. The separate whole-image spot hint can trigger additional warnings.

## Threshold selection

On 495 validation images, the script compared 121 pairs from 0.10 through 0.60 in 0.05 steps. It maximized the mean of the two class F1 scores while allowing up to three percentage points of precision loss per class and no increase in flagged images without either target. Only validation labels entered selection.

| Images | Mean F1 at 0.35 for both | Mean F1 at 0.25 hole and 0.35 stain | Flagged images without either target |
|---|---:|---:|---:|
| Validation | 0.513 | 0.548 | 3/316 → 3/316 |
| Test | 0.486 | 0.525 | 5/291 → 8/291 |
| Same test images recompressed at JPEG quality 82 | 0.480 | 0.512 | 5/291 → 7/291 |

The candidate failed both precision and false-alarm checks on test. Recompression is a sensitivity check on the same images. It adds no independent examples.

## Limits and next experiment

- **Capture overlap.** Of 475 test images, 438 have parseable filename timestamps. 434 fall within 60 seconds of a training image. This suggests shared capture sessions. It cannot establish that the same physical material appears in both sets. Group future splits by physical scrap and session before training. Record device and lighting where available.
- **Cross-source check.** The local FabricSpotDefect test set contains 70 distinct files with no identical SHA-256 hashes in the FabriD splits. Only one of 261 spot boxes matched a stain prediction, with two unmatched predictions. Spot annotations are a proxy for stains and the images include augmentation artifacts. This source was used in earlier project experiments. Avoid using this result as a real-world accuracy estimate.
- **Browser camera.** Chrome replayed landscape hole, portrait stain and square denim photos through video capture, square cropping, JPEG encoding, local inference and canvas rendering. Both marks were highlighted and denim had no boxes. The hole preview produced two boxes, so a box count cannot establish the number of physical holes. Real camera behavior still needs [field checks](../phase4/PRACTICAL_QA.md).
- **Next step.** Collect original, unaugmented photos with explicit hole and stain annotations and verified negatives. Reserve entire devices or sessions before tuning. Keep the independent fabric-style reserve separate.

## Reproduction

From the repository root in the configured aifabric environment, run the following with the local datasets and checkpoint present. Prediction caches stay under `.runtime/phase63`.

```powershell
python -m unittest phases.phase6.test_evaluation
python phases/phase6/collect_predictions.py
python phases/phase6/evaluate_detector.py
python phases/phase6/check_transfer.py
python phases/phase4/test_staging.py --browser
```
