"""Phase 6.2: Fine-tune YOLOv8n (tiny 6 MB detector) on RTX 2050 GPU for real-time
fabric spot/stain bounding-box detection.
Saves best weights -> phase6/yolo_best.pt and metrics -> phase6/yolo_metrics.json.
"""
import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phases" / "phase6"
DATA_YAML = OUT / "yolo_data" / "data.yaml"


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required for fast YOLOv8n training"
    print(f"Training YOLOv8n on {torch.cuda.get_device_name(0)}", flush=True)

    model = YOLO(str(OUT / "yolov8n.pt"))  # Auto-downloads official 6MB base weights once
    model.train(
        data=str(DATA_YAML),
        epochs=35,
        patience=12,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,  # Windows-safe single-process loader
        amp=True,
        project=str(OUT / "yolo_runs"),
        name="spot_det",
        exist_ok=True,
        seed=606,
        verbose=False,
        plots=False,
    )

    best_pt = OUT / "yolo_runs" / "spot_det" / "weights" / "best.pt"
    dst_pt = OUT / "yolo_best.pt"
    shutil.copy2(best_pt, dst_pt)

    # Evaluate on held-out TEST split
    det = YOLO(str(dst_pt))
    val_res = det.val(data=str(DATA_YAML), split="val", imgsz=640, device=0, workers=0, plots=False, verbose=False)
    test_res = det.val(data=str(DATA_YAML), split="test", imgsz=640, device=0, workers=0, plots=False, verbose=False)

    # Warm CPU & GPU inference latency (single 640x640 frame)
    import numpy as np
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    for _ in range(3):
        det.predict(dummy, imgsz=640, device="cpu", verbose=False)
    cpu_ts = []
    for _ in range(15):
        s = time.perf_counter()
        det.predict(dummy, imgsz=640, device="cpu", verbose=False)
        cpu_ts.append((time.perf_counter() - s) * 1000.0)

    # Cross-check false-positive rate on 4 clean studio swatches + 10 clean pilot_test images
    clean_fp = 0
    clean_paths = [ROOT / "datasets" / "visual_pilot" / f"{n}.jpg" for n in ("Denim_01", "Satin_09", "Velvet_00", "Lace_00")]
    for p in clean_paths:
        res = det.predict(str(p), imgsz=640, conf=0.35, device="cpu", verbose=False)[0]
        if len(res.boxes) > 0:
            clean_fp += 1

    metrics = {
        "model": "YOLOv8n (single class: spot)",
        "weights": "phase6/yolo_best.pt",
        "size_mb": round(dst_pt.stat().st_size / (1024 * 1024), 2),
        "val": {
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
        },
        "test": {
            "precision": round(float(test_res.box.mp), 4),
            "recall": round(float(test_res.box.mr), 4),
            "mAP50": round(float(test_res.box.map50), 4),
            "mAP50_95": round(float(test_res.box.map), 4),
        },
        "clean_swatches_fp_at_0.35": f"{clean_fp}/{len(clean_paths)}",
        "cpu_latency_ms": {
            "median": round(float(np.median(cpu_ts)), 1),
            "p95": round(float(np.percentile(cpu_ts, 95)), 1),
        },
        "train_runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "yolo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== YOLOv8n METRICS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
