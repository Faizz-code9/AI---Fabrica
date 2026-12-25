# Textile Loop AI model card

The local pilot suggests **visible fabric styles**. Users confirm the style and usable area. Fibre composition, material strength and the absence of damage cannot be established from a photo.

| Component | Configuration | Output |
|---|---|---|
| Baseline on 8765 | INT8 ONNX and original classifier | Fabric suggestions |
| Staging on 8766 | Marqo FashionCLIP v4, FP32 CPU, dark threshold 10 | Up to three supported styles |
| Optional spot classifier | Logistic head on the same 512 features, threshold 0.60 | Whole-image inspection hint |
| Optional FabriD detector | YOLOv8n, 640 pixels, confidence 0.35, IoU 0.45 | Possible holes and stains |

Staging normalizes a 224-pixel square RGB crop. Fine-tuning updated the last two visual transformer blocks, final normalization, projection and five-class head. The selected checkpoint is `phases/phase2/clip_lora_v4/unfreeze_last2_best.pt`. Quality failures, negative prompt matches and unsupported predictions can withhold suggestions. Scores are relative model outputs. They have no demonstrated calibration as probabilities of correctness.

The [fabric pilot](REPORT.md) covers the split, matched comparisons and known blur and Chiffon errors. The [defect evaluation](../phase6/REPORT.md) measures crop classification separately from localization. The detector can miss marks and flag harmless texture. Review every piece before cutting. The [historic model notes](../../docs/history/MODEL.md) cover earlier work.
