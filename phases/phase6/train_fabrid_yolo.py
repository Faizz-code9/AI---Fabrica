"""Phase 6.2 (v2): Fine-tune YOLOv8n (4 classes: needle mark, hole, missing yarn, stain)
on clean unaugmented FabriD v5 (CC BY 4.0) using RTX 2050 GPU.
Saves phases/phase6/fabrid_yolo_best.pt and phases/phase6/fabrid_yolo_metrics.json.
"""
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phases" / "phase6"
DATA_YAML = OUT / "fabrid_data" / "data.yaml"
CLASSES = ["needle mark", "hole", "missing yarn", "stain"]


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required for fast YOLOv8n training"
    print(f"Training 4-class YOLOv8n on {torch.cuda.get_device_name(0)}", flush=True)

    base_pt = OUT / "yolov8n.pt"
    model = YOLO(str(base_pt if base_pt.exists() else "yolov8n.pt"))
    model.train(
        data=str(DATA_YAML),
        epochs=40,
        patience=12,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,  # Windows-safe single-process loader
        amp=True,
        cos_lr=True,
        project=str(OUT / "yolo_runs"),
        name="fabrid_det",
        exist_ok=True,
        seed=606,
        verbose=False,
        plots=False,
    )

    best_pt = OUT / "yolo_runs" / "fabrid_det" / "weights" / "best.pt"
    dst_pt = OUT / "fabrid_yolo_best.pt"
    shutil.copy2(best_pt, dst_pt)

    det = YOLO(str(dst_pt))
    val_res = det.val(data=str(DATA_YAML), split="val", imgsz=640, device=0, workers=0, plots=False, verbose=False)
    test_res = det.val(data=str(DATA_YAML), split="test", imgsz=640, device=0, workers=0, plots=False, verbose=False)

    per_class = {}
    for i, name in enumerate(CLASSES):
        try:
            p, r, ap50, ap = test_res.box.class_result(i)
            per_class[name] = {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "mAP50": round(float(ap50), 4),
                "mAP50_95": round(float(ap), 4),
            }
        except Exception:
            per_class[name] = None

    # Warm CPU latency
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    for _ in range(3):
        det.predict(dummy, imgsz=640, device="cpu", verbose=False)
    cpu_ts = []
    for _ in range(15):
        s = time.perf_counter()
        det.predict(dummy, imgsz=640, device="cpu", verbose=False)
        cpu_ts.append((time.perf_counter() - s) * 1000.0)

    # Sweep clean swatch + pilot_test FP across confidence thresholds
    swatch_paths = [ROOT / "datasets/visual_pilot" / f"{n}.jpg" for n in ("Denim_01", "Satin_09", "Velvet_00", "Lace_00")]
    pilot_rows = list(csv.DictReader((ROOT / "phases/phase1/pilot_test.csv").open(encoding="utf-8-sig")))
    clean_pilot = []
    for r in pilot_rows[:12]:
        rel = r["path"].replace("\\", "/")
        for cand in (ROOT / rel, ROOT / "phases" / rel, ROOT / "datasets" / rel):
            if cand.exists():
                clean_pilot.append(cand)
                break

    fp_sweep = {}
    for th in (0.25, 0.35, 0.45, 0.50):
        sw_fp = sum(1 for p in swatch_paths if len(det.predict(str(p), imgsz=640, conf=th, device="cpu", verbose=False)[0].boxes) > 0)
        pl_fp = sum(1 for p in clean_pilot if len(det.predict(str(p), imgsz=640, conf=th, device="cpu", verbose=False)[0].boxes) > 0)
        fp_sweep[str(th)] = {"swatches_fp": f"{sw_fp}/{len(swatch_paths)}", "pilot_sample_fp": f"{pl_fp}/{len(clean_pilot)}"}

    # Check demo defect images (10-13)
    demo_checks = {}
    for fn in ("10_defect_hole.jpg", "11_defect_stain.jpg", "12_defect_missing_yarn.jpg", "13_defect_needle_mark.jpg"):
        dp = ROOT / "demo" / fn
        if dp.exists():
            res = det.predict(str(dp), imgsz=640, conf=0.35, device="cpu", verbose=False)[0]
            demo_checks[fn] = [
                {"label": res.names[int(c)], "conf": round(float(cf), 3)}
                for c, cf in zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy())
            ] if res.boxes is not None and len(res.boxes) else []

    metrics = {
        "model": "YOLOv8n (4-class FabriD v5: needle mark, hole, missing yarn, stain)",
        "weights": "phases/phase6/fabrid_yolo_best.pt",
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
        "test_per_class": per_class,
        "fp_sweep": fp_sweep,
        "demo_checks_at_0.35": demo_checks,
        "cpu_latency_ms": {
            "median": round(float(np.median(cpu_ts)), 1),
            "p95": round(float(np.percentile(cpu_ts, 95)), 1),
        },
        "train_runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "fabrid_yolo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== FABRID YOLOv8n METRICS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
