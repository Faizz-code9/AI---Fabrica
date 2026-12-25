"""Evaluate a fresh session trial and the incumbent on identical image-level holdouts."""
import csv
import hashlib
import json
from collections import Counter
from PIL import Image, ImageOps
from ultralytics import YOLO

from session_trial import WORK, HERE
from evaluate_detector import score, BASE


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def predict(path, mapping, paths):
    model = YOLO(str(path))
    assert [model.names[k] for k in mapping]==["hole","stain"]
    for i in range(0,len(paths),8):
        batch=[]
        for p in paths[i:i+8]:
            with Image.open(p) as src:
                batch.append(ImageOps.exif_transpose(src).convert("RGB"))
        results=model.predict(batch,conf=.35,iou=.45,classes=list(mapping),device=0,
                              imgsz=640,verbose=False,rect=True)
        for res in results:
            boxes=[]
            for x,y,w,h,conf,cls in res.boxes.data.tolist():
                height,width=res.orig_shape
                x,y,w,h=x/width,y/height,(w-x)/width,(h-y)/height
                if w>.005 and h>.005:
                    boxes.append([mapping[int(cls)],conf,*[round(t,4) for t in (x,y,w,h)]])
            yield sorted(boxes,key=lambda b:round(b[1],3),reverse=True)[:12]


def checkpoint(name):
    pointer=WORK/(name+"_checkpoint.txt")
    return WORK/pointer.read_text() if pointer.exists() else WORK/"runs"/name/"weights/best.pt"


def grouped_score(trial,manifest,split):
    subset=[r for r in manifest if r["split"]==split]
    assert len(subset)=={"val":217,"test":654}[split]
    paths=[WORK/"images"/split/r["file"] for r in subset]
    rows=[]
    for p,boxes in zip(paths,predict(trial,{0:1,1:3},paths),strict=True):
        truth=[]
        for line in (WORK/"labels"/split/(p.stem+".txt")).read_text().splitlines():
            c,*coords=map(float,line.split())
            truth.append([1 if c==0 else 3,*coords])
        rows.append(dict(truth=truth,boxes=boxes))
    return score(rows,BASE)


def run(validation=False):
    trial=checkpoint("pilot")
    live=HERE/"fabrid_yolo_best.pt"
    manifest=list(csv.DictReader((WORK/"manifest.csv").open()))
    assert len({r["sha256"] for r in manifest})==len(manifest)==2624
    if validation:
        summary={}
        for name in ("pilot","focused"):
            pt=checkpoint(name)
            epochs=list(csv.DictReader((pt.parents[1]/"results.csv").open()))
            summary[name]=dict(weights=digest(pt),epochs=len(epochs),
                               validation=grouped_score(pt,manifest,"val"))
            print(name,summary[name])
        (HERE/"session_validation.json").write_text(json.dumps(summary,indent=2)+"\n")
        return
    out=dict(grouped_test=grouped_score(trial,manifest,"test"),manifest=digest(WORK/"manifest.csv"),
             train_split=Counter(r["split"] for r in manifest))
    print(out)
    ext=WORK/"external"
    items=list(csv.DictReader((ext/"manifest.csv").open()))
    known={digest(p) for p in (HERE/"fabrid_data/images").glob("*/*.jpg")}
    assert len({r["sha256"] for r in items})==len(items)==71
    assert not known.intersection(r["sha256"] for r in items)
    for r in items:
        assert digest(ext/r["file"])==r["sha256"]
        with Image.open(ext/r["file"]) as im:
            r["shape"]=im.size
    for name,pt,mapping in [("candidate",trial,{0:1,1:3}),
                            ("focused",checkpoint("focused"),{0:1,1:3}),
                            ("incumbent",live,{1:1,3:3})]:
        counts={}
        for label in ("hole","stain","clean"):
            group=[r for r in items if r["label"]==label]
            assert len(group)==(23 if label=="hole" else 24)
            flags=Counter()
            for shape in sorted({r["shape"] for r in group}):
                paths=[ext/r["file"] for r in group if r["shape"]==shape]
                for boxes in predict(pt,mapping,paths):
                    labels={b[0] for b in boxes}
                    flags["any"]+=bool(labels)
                    flags["hole"]+=1 in labels
                    flags["stain"]+=3 in labels
            counts[label]=dict(images=len(group), **flags)
        out[name]=dict(weights=digest(pt),external=counts)
        print(name,counts)
    (HERE/"session_results.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--validation",action="store_true")
    run(parser.parse_args().validation)
