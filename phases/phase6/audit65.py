"""Verify label geometry, grouping and pixel-level duplicates for the detector trial."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from PIL import Image, ImageOps
from collect_external import DEST
from evaluate_detector import iou
from fresh_sample import FRESH
from session_trial import HERE, WORK

REVIEWED = {
    "train/train_0994_IMG_20260714_183321.txt": "one diagonal tear in blue fabric",
    "test/train_0412_IMG_20260506_030425.txt": "one hole in woven fabric",
    "test/val_0069_IMG_20260506_002910.txt": "same dark mark at the upper left",
}


def reviewed_copy():
    """Make a new label directory. Original annotations and previous metrics stay fixed."""
    target = FRESH.parent / "reviewed_labels"
    log = {}
    for path in sorted((WORK/"labels").glob("*/*.txt")):
        rel = path.relative_to(WORK/"labels").as_posix()
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = path.read_bytes()
        if rel in REVIEWED:
            lines = raw.decode().splitlines()
            counts = Counter()
            geometry([list(map(float,line.split())) for line in lines], counts)
            if len(lines)!=2 or counts["near_duplicate"]!=1:
                raise ValueError(f"Recheck changed annotations in {rel}")
            # Preserve the larger of the two reviewed boxes.
            kept = max(lines,key=lambda line:float(line.split()[3])*float(line.split()[4]))
            log[rel] = dict(reason=REVIEWED[rel],original=lines,kept=kept)
            raw = (kept+"\n").encode()
        dst.write_bytes(raw)
    if set(log)!=set(REVIEWED):
        raise ValueError("Missing reviewed records")
    return log


def geometry(truth, counts):
    rectangles = []
    for c,x,y,w,h in truth:
        if c not in (0,1,3) or not (0<w<=1 and 0<h<=1 and 0<=x<=1 and 0<=y<=1):
            raise ValueError("Invalid box")
        rect = [x-w/2,y-h/2,w,h]
        counts["boxes"] += 1
        if min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2)<-1e-5:
            counts["outside"] += 1
        if any(c==other and iou(rect,previous)>.9 for other,previous in rectangles):
            counts["near_duplicate"] += 1
        if w*h < .05**2:
            counts["small"] += 1
        rectangles.append((c,rect))


def audit():
    summary = {}
    for split in ("train","val","test"):
        counts = Counter()
        for path in sorted((WORK/"labels"/split).glob("*.txt")):
            counts["images"] += 1
            geometry([list(map(float,line.split())) for line in path.read_text().splitlines()
                      if line.strip()], counts)
        summary[split]=dict(counts)
    seen = {}
    for folder in (DEST,FRESH):
        duplicates=[]
        with (folder/"manifest.csv").open() as f:
            for row in csv.DictReader(f):
                p=folder/row["file"]
                assert sha256(p.read_bytes()).hexdigest()==row["sha256"]
                with Image.open(p) as im:
                    rgb=ImageOps.exif_transpose(im).convert("RGB")
                    key=(rgb.size,sha256(rgb.tobytes()).hexdigest())
                if key in seen:
                    duplicates.append([seen[key],str(p.relative_to(WORK.parent))])
                seen[key]=str(p.relative_to(WORK.parent))
        summary[folder.parent.name+"_pixel_duplicates"]=duplicates
    return summary


if __name__=="__main__":
    result=audit()
    result["reviewed_changes"]=reviewed_copy()
    print("Reviewed",len(result["reviewed_changes"]),"duplicate pairs")
    (HERE/"audit65.json").write_text(json.dumps(result,indent=2)+"\n")
