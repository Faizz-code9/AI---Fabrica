"""Frozen Phase 6.5 comparison, using a separate, previously unscored sample."""
from collections import Counter
import csv
import json
from PIL import Image, ImageOps
from ultralytics import YOLO

from audit65 import geometry
from compare_sessions import checkpoint, digest, grouped_score
from evaluate_detector import score, BASE, HERE
from fresh_sample import FRESH
from larger_trial import RUN, WORK
from stain_boxes import read_labels
from tiles import windows, project, merge


def scan(model, mapping, photo):
    w,h = photo.size
    regions = [(0,0,w,h), *windows(w,h)]
    # Separate calls preserve the normal rectangular letterbox for the full frame.
    settings = dict(imgsz=640, conf=.35, iou=.45, classes=list(mapping),
                    device=0, rect=True, verbose=False)
    full = model.predict(photo, **settings)
    crops = model.predict([photo.crop(r) for r in regions[1:]], **settings)
    boxes = []
    for i,(region,result) in enumerate(zip(regions, full+crops, strict=True)):
        for x1,y1,x2,y2,conf,c in result.boxes.data.tolist():
            height,width = result.orig_shape
            local = [mapping[int(c)],conf,x1/width,y1/height,(x2-x1)/width,(y2-y1)/height]
            boxes.append(project(local,region,photo.size))
        if i==0:
            single = merge(boxes)
    return {"full":single,"combined":merge(boxes)}


def summarize(rows):
    summary={}
    for category in ("hole","stain","clean"):
        group = [r for r in rows if r["label"]==category]
        flags = [{b[0] for b in r["boxes"]} for r in group]
        summary[category]=dict(images=len(group),hole=sum(1 in s for s in flags),
                               stain=sum(3 in s for s in flags),any=sum(bool(s) for s in flags))
    annotated=[r for r in rows if r["label"]!="hole"]
    summary["localization"]=score(annotated,BASE)["stain"]
    return summary


def main():
    with (FRESH/"manifest.csv").open() as f:
        items=list(csv.DictReader(f))
    truth={p.name:t for _,p,t in read_labels(FRESH)}
    assert len(truth)==48 and len(items)==71
    sizes=Counter()
    for t in truth.values():
        geometry(t,sizes)
    out={"external_annotations":dict(sizes),"manifest_sha256":digest(FRESH/"manifest.csv")}
    with (WORK/"manifest.csv").open() as f:
        manifest=list(csv.DictReader(f))
    for name,path,mapping in [
        ("incumbent",HERE/"fabrid_yolo_best.pt",{1:1,3:3}),
        ("focused",checkpoint("focused"),{0:1,1:3}),
        ("larger",RUN/(RUN/"best.txt").read_text(),{0:1,1:3})]:
        model=YOLO(str(path))
        assert [model.names[k] for k in mapping]==["hole","stain"]
        rows={"full":[],"combined":[]}
        for item in items:
            p=FRESH/item["file"]
            assert digest(p)==item["sha256"]
            with Image.open(p) as src:
                photo=ImageOps.exif_transpose(src).convert("RGB")
            for mode,boxes in scan(model,mapping,photo).items():
                rows[mode].append(dict(file=p.name,label=item["label"],truth=truth.get(p.name),
                                       boxes=boxes))
        (RUN/(name+"_boxes.json")).write_text(json.dumps(rows))
        out[name]={"weights":digest(path),**{m:summarize(r) for m,r in rows.items()}}
        del model
        if name!="incumbent":
            out[name]["validation"]=grouped_score(path,manifest,"val")
        print(name,out[name],flush=True)
    (HERE/"tile_results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
