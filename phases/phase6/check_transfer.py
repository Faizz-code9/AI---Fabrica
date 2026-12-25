"""Cross-source stress check of FabriD localization only, using spot as a stain proxy."""
from evaluate_detector import score, BASE
from collect_predictions import HERE, DATA, WEIGHTS
from PIL import Image, ImageOps
from ultralytics import YOLO
import hashlib
import json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    model = YOLO(str(WEIGHTS))
    assert model.names[3] == "stain"
    known = {digest(p) for p in (DATA/"images").glob("*/*.jpg")}
    source = HERE / "yolo_data"
    paths = sorted((source / "images/test").glob("*.jpg"))
    assert len(paths) == 70
    unique = set()
    rows = []
    for path in paths:
        key = digest(path)
        assert key not in known and key not in unique
        unique.add(key)
        truth = []
        label = source / "labels/test" / (path.stem+".txt")
        for line in label.read_text().splitlines():
            if line.strip():
                cls, x, y, w, h = map(float, line.split())
                assert cls == 0
                truth.append([3, x, y, w, h])
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        result = model.predict(im, imgsz=640, conf=.35, iou=.45, classes=[1,3],
                               device="cpu", verbose=False)[0]
        boxes = []
        for x, y, w, h, conf, cls in result.boxes.data.tolist():
            x, y, w, h = x/im.width, y/im.height, (w-x)/im.width, (h-y)/im.height
            if w > .005 and h > .005:
                boxes.append([int(cls), conf, *[round(z,4) for z in (x,y,w,h)]])
        rows.append(dict(truth=truth, boxes=boxes))
    report = dict(images=len(rows), unique_hashes=len(unique), weights=digest(WEIGHTS),
                  spot_as_stain=score(rows, BASE)["stain"],
                  images_with_spot_labels=sum(bool(r["truth"]) for r in rows),
                  images_with_stain_predictions=sum(any(b[0]==3 for b in r["boxes"]) for r in rows))
    print(report)
    (HERE / "transfer_metrics.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
