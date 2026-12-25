"""Run deterministic capture variations on development images only."""
import csv
import hashlib
import json
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from phases.phase4.fp32_backend import StagingModel, CKPT_PATH


def resolve_photo(relative):
    base = "phases" if relative.startswith("phase1/") else "datasets"
    return ROOT / base / relative


def views(path):
    yield "original", path.read_bytes()
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
    rgb.thumbnail((1024, 1024))
    for name, image in [
        ("jpeg35", rgb),
        ("dim", ImageEnhance.Brightness(rgb).enhance(.55)),
        ("bright", ImageEnhance.Brightness(rgb).enhance(1.35)),
        ("blur", rgb.filter(ImageFilter.GaussianBlur(min(rgb.size) / 140))),
        ("rotate90", rgb.transpose(Image.Transpose.ROTATE_90)),
    ]:
        buf = BytesIO()
        image.save(buf, "JPEG", quality=35 if name == "jpeg35" else 92)
        yield name, buf.getvalue()


def main(checkpoint_path=CKPT_PATH, output=None, device="cpu"):
    model = StagingModel(ckpt_path=checkpoint_path, device=device)
    split = ROOT / "phases/phase1/validation.csv"
    with split.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    results = {}
    for row in rows:
        for name, raw in views(resolve_photo(row["path"])):
            pred = model.analyze_bytes(raw)
            results.setdefault(name, []).append(dict(path=row["path"], label=row["label"], **pred))
    summary = {}
    for name, items in results.items():
        counts = Counter()
        for item, base in zip(items, results["original"]):
            label, top = item["label"], item["top"]
            counts["changed"] += top != base["top"]
            if label == "Other":
                counts["unsupported"] += 1
                counts["false_suggestions"] += top != "Other"
            else:
                counts["supported"] += 1
                counts["correct"] += top == label
                counts["withheld"] += top == "Other"
                counts["wrong_style"] += top not in (label, "Other")
                counts[label] += top == label
        summary[name] = dict(counts)
        print(name, dict(counts), flush=True)
    with checkpoint_path.open("rb") as f:
        checkpoint = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(checkpoint=checkpoint, split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
                  summary=summary, results=results)
    dest = output or Path(__file__).with_name("validation_stress.json")
    dest.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
