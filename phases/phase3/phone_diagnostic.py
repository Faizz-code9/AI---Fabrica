"""Frozen second Kaggle diagnostic. The independent Commons reserve is excluded."""
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import Image
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / ".runtime/phone_diagnostic"
PREVIOUS = ROOT / "datasets/phone_test/kaggle"
URL = "https://api.kaggle.com/v1/datasets/download/fabricclassbd/fabric-classification"


def sample():
    old = set(json.loads((PREVIOUS/"manifest.json").read_text()))
    files = sorted(set(json.loads((ROOT/"experiment/kaggle_files.json").read_text()))-old)
    rng = random.Random(20261225)
    chosen = []
    for label, n in (("denim",24),("cord",8),("canvas",8),("fleece",8)):
        candidates = [p for p in files if p.startswith("MergedDataset/"+label+"/")
                      and p.lower().endswith(".jpg") and len(p.split("/"))==3]
        chosen.extend(rng.sample(candidates,n))
    return chosen


def local(name):
    return CACHE/(name.split("/")[1]+"_"+Path(name).name)


def fetch(name):
    p=local(name)
    if p.exists():
        return
    for attempt in range(3):
        try:
            r=requests.get(URL,params={"fileName":name},timeout=35)
            r.raise_for_status()
            with Image.open(BytesIO(r.content)) as im:
                if im.format!="JPEG" or im.width*im.height>24000000:
                    raise ValueError(name)
                im.verify()
            p.write_bytes(r.content)
            return
        except (requests.RequestException,OSError):
            time.sleep(2**attempt)
    print("Missing",name,flush=True)


def download():
    CACHE.mkdir(exist_ok=True,parents=True)
    chosen=sample()
    (CACHE/"selection.json").write_text(json.dumps(chosen,indent=2))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,chosen))
    print("Available",sum(local(p).exists() for p in chosen),"of",len(chosen))


def audit():
    from check_phone_reserve import perceptual, rows
    known=rows(ROOT/"phases/phase1/manifest.csv")
    hashes={r["sha256"] for r in known}
    phashes=[int(r["phash"],16) for r in known]
    # Never open or score the phone reserve. Its credits provide file digests.
    for p in (HERE/"phone_review").rglob("credits.csv"):
        hashes.update(r["sha256"] for r in rows(p))
    for p in [*PREVIOUS.glob("*.jpg"),*(ROOT/"phases/phase1/v5_review").glob("*.jpg")]:
        hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
        with Image.open(p) as im:
            phashes.append(perceptual(im))
    records=[]
    for name in sample():
        p=local(name)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            device=str(im.getexif().get(272,"")).strip("\x00 ")
            ph=perceptual(im)
        nearest=min((ph^other).bit_count() for other in phashes)
        status=("duplicate" if digest in hashes else "near_duplicate" if nearest<=6
                else "unknown_device" if not device else "include")
        records.append(dict(member=name,sha256=digest,device=device,distance=nearest,status=status))
        hashes.add(digest)
        phashes.append(ph)
    print(Counter(r["status"] for r in records),Counter(r["device"] for r in records))
    (HERE/"phone_sample.json").write_text(json.dumps(records,indent=2)+"\n")


def evaluate(baseline=False):
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=HERE/"phone_sample.json"
    records=json.loads(manifest.read_text())
    assert [r["member"] for r in records]==sample()
    if baseline:
        from screening import ACTIVE, build, quality, studio_rank, classifier
        from fashionclip import image_vector
        checkpoint=digest(ROOT/"experiment/clip_head.npz")
        assert classifier() is not None
        matrix=build(ACTIVE)
    else:
        from phases.phase4.fp32_backend import StagingModel, CKPT_PATH
        checkpoint=digest(CKPT_PATH)
        assert checkpoint==json.loads((HERE/"validation_stress.json").read_text())["checkpoint"]
        model=StagingModel(device="cpu",dark_thresh=10,margin=0)
    results=[]
    for r in records:
        if r["status"]!="include":
            continue
        path=local(r["member"])
        assert digest(path)==r["sha256"]
        if baseline:
            warning=quality(path)
            matches=[]
            if not warning:
                matches,warning=studio_rank(image_vector(path),ACTIVE,matrix)
            result=dict(top=matches[0] if matches and not warning else "Other",warning=warning)
        else:
            result=model.analyze_bytes(path.read_bytes())
        results.append(dict(member=r["member"],category=r["member"].split("/")[1],
                            first=result["top"],warning=result["warning"]))
    summary={c:dict(Counter(r["first"] for r in results if r["category"]==c))
             for c in ("denim","cord","canvas","fleece")}
    print(summary)
    output=dict(checkpoint=checkpoint,manifest=digest(manifest),summary=summary,results=results)
    filename="phone_baseline.json" if baseline else "phone_diagnostic.json"
    (HERE/filename).write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["download","audit","evaluate","baseline"],nargs="?",default="download")
    step=parser.parse_args().step
    {"download":download,"audit":audit,"evaluate":evaluate,"baseline":lambda:evaluate(True)}[step]()
