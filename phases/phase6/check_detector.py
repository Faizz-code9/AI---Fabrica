"""Repeat the two-class pilot check without training or changing any weights."""
import csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def main():
    detector = YOLO(str(Path(__file__).with_name("fabrid_yolo_best.pt")))
    assert [detector.names[i] for i in (1, 3)] == ["hole", "stain"]
    with (ROOT / "phases/phase1/pilot_test.csv").open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    assert len({r["path"] for r in rows}) == len(rows) == 60
    hits = {0.30: [], 0.35: []}
    for row in rows:
        path = next((base / row["path"] for base in (ROOT/"datasets", ROOT/"phases", ROOT)
                     if (base / row["path"]).is_file()), None)
        if path is None:
            raise FileNotFoundError(row["path"])
        result = detector.predict(str(path), imgsz=640, conf=0.30, iou=0.45,
                                  classes=[1, 3], device="cpu", verbose=False)[0]
        for threshold, flagged in hits.items():
            if any(score >= threshold for score in result.boxes.conf.tolist()):
                flagged.append(row["path"])
    for threshold, flagged in hits.items():
        print(f"{threshold:.2f}: {len(flagged)}/{len(rows)} flagged", flagged)


if __name__ == "__main__":
    main()
