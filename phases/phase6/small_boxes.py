"""Measure recall by box area on the incumbent's historical diagnostic split."""
from collections import Counter
import json
from PIL import Image, ImageOps
from ultralytics import YOLO
from compare_tiles import scan
from evaluate_detector import iou, score, BASE, HERE
from session_trial import DATA


def recall_counts(rows):
    counts=Counter()
    for row in rows:
        targets=[]
        for cls,x,y,w,h in row["truth"]:
            if cls in (1,3):
                size="small" if w*h<.0025 else "larger"
                counts[size]+=1
                targets.append((cls,[x-w/2,y-h/2,w,h],size))
        for k,confidence,*box in sorted(row["boxes"],key=lambda b:round(b[1],3),reverse=True):
            if confidence<=.35:
                continue
            overlap,index=max(((iou(box,t),i) for i,(c,t,_) in enumerate(targets)
                               if c==k), default=(0,-1))
            if overlap>=.5:
                _,_,size=targets.pop(index)
                counts[size+"_matched"]+=1
    return dict(counts)


if __name__=="__main__":
    detector=YOLO(str(HERE/"fabrid_yolo_best.pt"))
    rows={"full":[],"combined":[]}
    paths=sorted((DATA/"images/test").glob("*.jpg"))
    assert len(paths)==475
    for i,p in enumerate(paths):
        labels=(DATA/"labels/test"/(p.stem+".txt")).read_text()
        truth=[list(map(float,line.split())) for line in labels.splitlines() if line.strip()]
        with Image.open(p) as im:
            photo=ImageOps.exif_transpose(im).convert("RGB")
        for mode,boxes in scan(detector,{1:1,3:3},photo).items():
            rows[mode].append(dict(truth=truth,boxes=boxes))
        if i%100==0:
            print(i,flush=True)
    result={}
    for mode,items in rows.items():
        metrics=score(items,BASE)
        counts=recall_counts(items)
        assert sum(counts.get(s+"_matched",0) for s in ("small","larger"))==sum(
            metrics[c]["tp"] for c in ("hole","stain"))
        result[mode]=dict(metrics,areas=counts)
    print(result)
    (HERE/"small_box_results.json").write_text(json.dumps(result,indent=2)+"\n")
