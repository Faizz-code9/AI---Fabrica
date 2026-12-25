"""Encode only the audited development split unless explicitly evaluating pilot_test."""
import argparse
import csv
import hashlib
from io import BytesIO
import numpy as np
import torch
from stress_validation import ROOT, CKPT_PATH, StagingModel, views, resolve_photo
from phases.phase4.fp32_backend import quality_q10, ACTIVE, NEGATIVE


@torch.inference_mode()
def encode(pilot=False):
    with (ROOT/"phases/phase1/manifest.csv").open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["split"] in
              ({"pilot_test"} if pilot else {"train","validation"})]
    assert len(rows)==(60 if pilot else 638)
    model=StagingModel(device="cuda")
    samples=[]
    for i,r in enumerate(rows):
        path=resolve_photo(r["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError(path)
        variants=views(path) if r["split"]=="validation" else [("original",path.read_bytes())]
        for name,raw in variants:
            samples.append((r["path"],r["split"],r["label"],r["source_label"],r["group"],
                            name,bool(quality_q10(BytesIO(raw))),model._preprocess(BytesIO(raw))))
        if i%100==0:
            print(i,flush=True)
    features=[]
    logits=[]
    for i in range(0,len(samples),16):
        x=torch.cat([s[-1] for s in samples[i:i+16]]).to(model.device)
        vec=model.net.encode(x)
        features.append(vec.cpu().numpy())
        logits.append(model.net.head(vec).cpu().numpy())
    X=np.concatenate(features)
    sem=(X@model.text_matrix.T).argmax(axis=1)
    blocked=(sem>=len(ACTIVE))&(sem<len(ACTIVE)+len(NEGATIVE))
    data={k:np.array([s[i] for s in samples]) for i,k in enumerate(
        ["path","split","label","source","group","view","bad"])}
    out=ROOT/".runtime/style_trial"
    out.mkdir(exist_ok=True,parents=True)
    np.savez(out/("pilot.npz" if pilot else "development.npz"),**data,
             blocked=blocked,X=X,logits=np.concatenate(logits),classes=model.labels,
             checkpoint=hashlib.sha256(CKPT_PATH.read_bytes()).hexdigest())
    print(X.shape,model.labels)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    encode(parser.parse_args().pilot)
