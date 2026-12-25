"""Collect CPU predictions for offline operating-point and JPEG robustness checks."""
from pathlib import Path
import hashlib
from io import BytesIO
import json
from PIL import Image, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA = HERE / "fabrid_data"
CACHE = HERE.parents[1] / ".runtime" / "phase63"
WEIGHTS = HERE / "fabrid_yolo_best.pt"


def collect():
    CACHE.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(WEIGHTS))
    assert [detector.names[i] for i in (1, 3)] == ["hole", "stain"]
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    for split, compress in (("val", False), ("test", False), ("test", True)):
        name = split + ("_jpeg82" if compress else "")
        paths = sorted((DATA / "images" / split).glob("*.jpg"))
        assert len(paths) == {"test": 475, "val": 495}[split]
        with (CACHE / (name + ".jsonl")).open("w") as out:
            for i, path in enumerate(paths):
                label = DATA / "labels" / split / (path.stem + ".txt")
                truth = [[float(x) for x in line.split()] for line in label.read_text().splitlines() if line.strip()]
                with Image.open(path) as src:
                    im = ImageOps.exif_transpose(src).convert("RGB")
                if compress:
                    buf = BytesIO()
                    im.thumbnail((640, 640))
                    im.save(buf, format="JPEG", quality=82)
                    im = Image.open(buf).convert("RGB")
                res = detector.predict(im, imgsz=640, conf=.10, iou=.45,
                                       classes=[1, 3], device="cpu", verbose=False)[0]
                rows = []
                for x, y, w, h, score, cls in res.boxes.data.tolist():
                    x, y, w, h = x/im.width, y/im.height, (w-x)/im.width, (h-y)/im.height
                    if w > .005 and h > .005:
                        rows.append([int(cls), score, *[round(z, 4) for z in (x,y,w,h)]])
                print(json.dumps(dict(file=path.name, weights=digest, truth=truth, boxes=rows)), file=out)
                if i % 100 == 0:
                    print(name, i, flush=True)
        print(name, "complete")


if __name__ == "__main__":
    collect()
