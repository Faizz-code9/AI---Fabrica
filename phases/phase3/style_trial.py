"""Train lightweight alternatives on frozen v4 embeddings. No service writes."""
from pathlib import Path
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/".runtime/style_trial"


def metrics(data, pred, mask):
    truth=data["label"]
    classes=data["classes"]
    matrix=confusion_matrix(truth[mask],pred[mask],labels=classes)
    unsupported=mask & (truth=="Other")
    chiffon=unsupported & (data["source"]=="Chiffon")
    return dict(correct=int(np.diag(matrix)[:-1].sum()),false=int((unsupported & (pred!="Other")).sum()),
                chiffon_as_satin=int((chiffon & (pred=="Satin")).sum()),
                chiffon_total=int(chiffon.sum()),wrong_style=int((mask & (truth!="Other") &
                (pred!="Other") & (pred!=truth)).sum()),matrix=matrix.tolist())


def fit(data):
    train=data["split"]=="train"
    assert train.sum()==601 and data["classes"][-1]=="Other"
    y=data["label"][train].astype("U16")
    y[(data["source"][train]=="Chiffon") & (y=="Other")]="Chiffon"
    groups=data["group"][train]
    assert not set(groups).intersection(data["group"][~train])
    # Limit the influence of repeated views, then balance the six training classes.
    _,index,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weights=1/counts[index].astype(float)
    for c in np.unique(y):
        weights[y==c]*=len(y)/(len(np.unique(y))*weights[y==c].sum())
    head=LogisticRegression(C=10, max_iter=1500, tol=1e-7)
    head.fit(data["X"][train],y,sample_weight=weights)
    return head


def predict(data,head):
    classes=data["classes"]
    logits=data["logits"]
    probs=np.exp(logits-logits.max(axis=1,keepdims=True))
    probs/=probs.sum(axis=1,keepdims=True)
    aux=head.predict_proba(data["X"])
    revised=np.stack([aux[:,head.classes_==c].sum(axis=1) for c in classes],axis=1)
    revised[:,-1]+=aux[:,head.classes_=="Chiffon"].ravel()
    baseline=classes[probs.argmax(axis=1)]
    veto=(baseline=="Satin") & (head.predict(data["X"])=="Chiffon")
    variants=dict(v4=baseline, chiffon_check=np.where(veto,"Other",baseline),
                  blend=classes[(probs+revised).argmax(axis=1)])
    return {name:np.where(data["bad"]|data["blocked"],"Other",pred)
            for name,pred in variants.items()}


def main():
    data=dict(np.load(CACHE/"development.npz",allow_pickle=False))
    head=fit(data)
    variants=predict(data,head)
    saved=json.loads((HERE/"validation_stress.json").read_text())
    assert saved["checkpoint"]==str(data["checkpoint"])
    results={}
    for view,records in saved["results"].items():
        mask=(data["split"]=="validation") & (data["view"]==view)
        assert mask.sum()==37
        old={r["path"]:r["top"] for r in records}
        assert all(old[path]==v for path,v in zip(data["path"][mask],variants["v4"][mask]))
        results[view]={name:metrics(data,pred,mask) for name,pred in variants.items()}
        print(view,[(k,v["correct"],v["false"],v["wrong_style"],v["chiffon_as_satin"])
                    for k,v in results[view].items()])
    np.savez(CACHE/"six_class_head.npz",weights=head.coef_,bias=head.intercept_,
             classes=head.classes_,checkpoint=data["checkpoint"])
    report=dict(labels=data["classes"].tolist(),checkpoint=str(data["checkpoint"]),
                training_chiffon=int(((data["source"]=="Chiffon")&(data["split"]=="train")).sum()),
                validation=results)
    (HERE/"style_trial.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
