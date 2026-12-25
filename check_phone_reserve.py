"""Verify the unscored phone reserve. Does not load a classifier."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "phases/phase3/phone_review"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def perceptual(im):
    gray = ImageOps.exif_transpose(im).convert("L").resize((32,32))
    values = dctn(np.asarray(gray,float),norm="ortho")[:8,:8].flatten()[1:]
    return int.from_bytes(np.packbits(values > np.median(values)).tobytes(),"big")


def verify():
    known = rows(ROOT / "phases/phase1/manifest.csv") + rows(ROOT / "phases/phase1/v5_review/queue.csv")
    hashes = {r["sha256"] for r in known}
    for path in (ROOT / "phases/phase2").glob("*/train.csv"):
        hashes.update(r["sha256"] for r in rows(path) if "sha256" in r)
    groups = set()
    counts, statuses = Counter(), Counter()
    targets = dict(Denim=50, Lace=50, Satin=50, Velvet=50, Other=100)
    phashes = [int(r["phash"],16) for r in known if "phash" in r]
    for row in rows(ROOT / "phases/phase1/v5_review/queue.csv"):
        path = ROOT / "phases/phase1/v5_review" / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Changed development file: "+str(path))
        with Image.open(path) as im:
            phashes.append(perceptual(im))
    for batch in [BASE, *sorted(p for p in BASE.glob("batch*") if p.is_dir())]:
        credits = {r["file"]: r for r in rows(batch / "credits.csv")}
        source = {r["sha1"][:8]+".jpg": r for r in json.loads((batch/"shortlist.json").read_text())}
        review = rows(batch / "review.csv")
        if len(review) != len(credits) or {r["file"] for r in review} != set(credits) or set(source) != set(credits):
            raise ValueError("Missing review, source or credit")
        for decision in review:
            name = decision["file"]
            x = credits[name]
            original = source[name]
            data = (batch/name).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha != x["sha256"] or hashlib.sha1(data).hexdigest() != original["sha1"]:
                raise ValueError("Content changed: "+name)
            with Image.open(batch / name) as im:
                ph = perceptual(im)
            distance = min((ph ^ prev).bit_count() for prev in phashes)
            phashes.append(ph)
            statuses[decision["status"]] += 1
            if decision["status"] == "reserve":
                if distance <= 6 or decision["label"] not in targets:
                    raise ValueError("Perceptual collision or invalid label: "+name)
                if sha in hashes or int(x["nearest_phash_distance"]) <= 6:
                    raise ValueError("Development or duplicate overlap: "+name)
                with Image.open(batch/name) as im:
                    model = str(im.getexif().get(272,'')).rstrip('\x00').strip()
                if not model or model != x["exif_model"] or model not in original["device"]:
                    raise ValueError("Missing phone provenance: "+name)
                if not original["artist"] or not original["license"] or original["license"] != x["license"]:
                    raise ValueError("Check rights: "+name)
                if any(r.get("group","").casefold() == "wm:"+x["artist"].casefold() for r in known):
                    raise ValueError("Prior contributor: "+name)
                if original["artist"] != x["artist"] or x["artist"].casefold() in groups:
                    raise ValueError("Correlated reserve items: "+name)
                groups.add(x["artist"].casefold())
                counts[decision["label"]] += 1
            hashes.add(sha)
    print("Verified originals:",sum(statuses.values()),"Review:",dict(statuses))
    for label, goal in targets.items():
        print(label, counts[label], "/", goal)
    return counts


if __name__ == "__main__":
    verify()
