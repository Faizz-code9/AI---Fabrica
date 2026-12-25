"""Compare fixed two-view rules using one batch and the original quality gate."""
import json
import sys
from io import BytesIO
import numpy as np
import torch

from style_trial import CACHE, HERE, metrics
from stress_validation import StagingModel, views, resolve_photo


@torch.inference_mode()
def main(pilot=False):
    data=dict(np.load(CACHE/("pilot.npz" if pilot else "development.npz"),allow_pickle=False))
    keep=data["split"]==("pilot_test" if pilot else "validation")
    model=StagingModel(device="cuda")
    ids=np.flatnonzero(keep)
    predictions={name:np.full(len(keep),"Other",dtype="U10") for name in ("v4","mirror","quarter_turn")}
    for i in ids:
        path=resolve_photo(data["path"][i])
        if data["bad"][i] or data["blocked"][i]:
            continue
        raw=next(raw for name,raw in views(path) if name==data["view"][i])
        x=model._preprocess(BytesIO(raw)).to(model.device)
        batch=torch.cat([x,x.flip(-1),torch.rot90(x,1,(-2,-1))])
        features=model.net.encode(batch)
        logits=model.net.head(features)
        for j,name in enumerate(predictions):
            probs=torch.softmax((logits[0]+logits[j])/2,dim=-1).cpu().numpy()
            predictions[name][i]=model._decide(probs,features[0].cpu().numpy())["top"]
    base=data["classes"][data["logits"].argmax(axis=1)]
    base[data["bad"]|data["blocked"]]="Other"
    assert np.array_equal(base[keep],predictions["v4"][keep])
    report={}
    for v in np.unique(data["view"][keep]):
        mask=keep&(data["view"]==v)
        report[str(v)]={k:metrics(data,p,mask) for k,p in predictions.items()}
        print(v,[(k,m["correct"],m["false"],m["wrong_style"]) for k,m in report[str(v)].items()])
    (HERE/("style_views_pilot.json" if pilot else "style_views.json")).write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main("--pilot" in sys.argv)
