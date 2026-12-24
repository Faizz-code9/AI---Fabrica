"""Fit linear classifiers on fixed, normalized embeddings. No holdout tuning."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report
from sklearn.model_selection import StratifiedGroupKFold
from screening import ACTIVE, build, rank, quality

root=Path('experiment')
exclude={'visual_pilot':{'Denim_13','Lace_10','Lace_14','Satin_10','Satin_14'},
         'holdout':{'Denim_02','Denim_05','Denim_07','Lace_01','Satin_09','Knitted_00','Knitted_01','Knitted_02','Chiffon_01','Chiffon_10'}}
families=['featherwale','reverie collection','soft rayon','micro velvet','stretch satin','printed guipure','crushed velvet','gavia','chiffon-like','stretch mesh','stretch corduroy','sherpa','chantilly','cotton crochet','heavyweight cotton','crepe back','duchesse']
seen=set()
def collect(folder):
    rows=[]
    for name,source in csv.reader(open(folder+'/sources.csv',encoding='utf8')):
        path=Path(folder)/name
        if path.stem in exclude.get(folder,set()): continue
        key=hashlib.sha256(path.read_bytes()).digest()
        if key in seen:continue
        seen.add(key)
        label=name.split('_')[0]
        group=next((word for word in families if word in source.lower()),source.split('/')[-1])
        rows.append((path,label if label in ACTIVE else 'Other',group))
    return rows

def matrix(rows,model):
    def feature(path):
        base=Path('expanded/vectors') if model=='clip' and path.parent.name!='holdout' else root/model/path.parent
        return np.load(base/(path.stem+'.npy'))
    return np.stack([feature(p) for p,_,_ in rows])

def train(x,y):
    return LogisticRegression(C=10,class_weight='balanced',max_iter=500).fit(x,y)

dev=collect('visual_pilot')+collect('expanded')
y=np.array([l for _,l,_ in dev])
groups=[g for _,_,g in dev]
metrics={}
models={}
for encoder in ('clip','mobile','efficient'):
    x=matrix(dev,encoder)
    pred=np.empty_like(y)
    for a,b in StratifiedGroupKFold(4,shuffle=True,random_state=814).split(x,y,groups):
        pred[b]=train(x[a],y[a]).predict(x[b])
    metrics[encoder]=float(balanced_accuracy_score(y,pred))
    models[encoder]=clf=train(x,y)
    np.savez(root/(encoder+'_head.npz'),labels=clf.classes_,weights=clf.coef_,bias=clf.intercept_)
print('Development count',len(y),'grouped CV macro recall',metrics)
selected=max(metrics,key=metrics.get)
print('Selected by CV',selected)
if '--test' not in sys.argv:sys.exit()
test=collect('holdout')
truth=np.array([l for _,l,_ in test])
base=build(ACTIVE)
zero=[];screen=[]
for (p,_,_),v in zip(test,matrix(test,'clip')):
    top,reason=rank(v,ACTIVE,base)
    zero.append(top[0])
    screen.append('Other' if quality(p) or reason else top[0])
predictions={'zero':zero,'screened':screen}
for name,model in models.items():
    predictions[name]=model.predict(matrix(test,name))
predictions['agreement']=[a if a==b else 'Other' for a,b in zip(screen,predictions[selected])]
with open(root/'results.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['file','actual','family_seen',*predictions])
    w.writerows(zip([p.name for p,_,_ in test],truth,[g in groups for _,_,g in test],*predictions.values()))
report={'development':metrics,'selected':selected}
for key,values in predictions.items():
    a=np.array(values)
    known=truth!='Other'
    shown=a!='Other'
    fresh=np.array([g not in groups for _,_,g in test])
    print(key,'known correct/total',sum((a==truth)&known),sum(known),'unsupported withheld/total',sum(~shown&~known),sum(~known),'new families correct/total',sum(fresh&(a==truth)),sum(fresh))
    report[key]=classification_report(truth,a,output_dict=True,zero_division=0)
(root/'metrics.json').write_text(json.dumps(report,indent=2))
