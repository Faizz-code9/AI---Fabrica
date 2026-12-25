# Additional fine-tuning trial

**Decision — keep v4 in staging.** Both runs lost two correct recognitions and added one unsupported suggestion on the original validation photos. Neither improved blur performance. No model was promoted.

Each cell shows correct first choices out of 28 supported photos, followed by false suggestions out of nine unsupported photos. All six conditions use the same 37 validation files. These are repeated measurements.

| Condition | [v4](../phase3/validation_stress.json) | [Trial, 607 training images](v5_trial/stress.json) | [Control, 601 training images](v5_control/stress.json) |
|---|---|---|---|
| Original | 26 / 1 | 24 / 2 | 24 / 2 |
| JPEG quality 35 | 24 / 1 | 22 / 1 | 22 / 1 |
| Dim | 22 / 1 | 21 / 2 | 21 / 1 |
| Bright | 23 / 1 | 21 / 2 | 20 / 1 |
| Blur | 18 / 0 | 18 / 0 | 18 / 0 |
| Rotation | 22 / 2 | 22 / 1 | 22 / 1 |

The trial added five Chiffon examples labelled Other and one Satin. The Swiss Dot pair shares a group. We held back four Silk Chiffon images and one Solid Polyester Satin because the broad family names also occur in historical diagnostics. The original v4 training set already includes examples from these broad families. Catalogue diagnostics cannot establish independence across product families.

Both runs started from the same v4 checkpoint. One epoch updated the final two vision blocks, final normalization, projection and classifier with randomized lighting, blur, crop and rotation. We used seed 42 and the existing q10 inference policy. The single seed and different minibatch ordering limit causal conclusions. Both runs logged an EXIF metadata warning and completed. All training file hashes matched.

Run `python phase2/v5_trial.py` and `python phase2/v5_trial.py --control` in the aifabric environment. Existing checkpoints are reused for validation. The [trial script](v5_trial.py) records training manifests and checkpoint hashes. No historical test or independent phone images were scored in these trials.

## Next data priority

Seek phone captures with verified device, label, reuse terms and distinct physical items. Reserve evaluation items before training. The [iBUG Fabrics dataset](https://ibug.doc.ic.ac.uk/resources/fabrics/) uses a custom photometric stereo sensor, so it does not fill the ordinary phone capture gap.
