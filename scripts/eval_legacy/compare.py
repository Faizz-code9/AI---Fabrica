from pathlib import Path
import csv
import numpy as np
from screening import BASE,CANDIDATES,ACTIVE,build,rank,quality
from collections import Counter
from fashionclip import image_vector
import importlib.util

def evaluate(labels,name):
    matrix=build(labels)
    rows=[]
    seen=set()
    for p in sorted(Path('expanded/vectors').glob('*.npy')):
        actual=p.stem.split('_')[0]
        top,reason=rank(np.load(p),labels,matrix)
        photo=Path('visual_pilot' if actual in BASE else 'expanded')/(p.stem+'.jpg')
        import hashlib
        digest=hashlib.sha256(photo.read_bytes()).digest()
        if digest in seen: continue
        seen.add(digest)
        rows.append([p.stem,actual,*top,quality(photo) or reason])
    with open('expanded/'+name+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sample','tag','first','second','third','warning'])
        w.writerows(rows)
    print(name,len(rows))
    unsupported=[r for r in rows if r[1] not in labels]
    print('unsupported flagged',sum(bool(r[5]) for r in unsupported),len(unsupported))
    for label in CANDIDATES:
        subset=[r for r in rows if r[1]==label]
        print(label,len(subset),sum(r[2]==label for r in subset),sum(label in r[2:5] for r in subset),sum(bool(r[5]) for r in subset))
    accepted=[r for r in rows if not r[5] and r[1] in labels]
    print('accepted correct/total',sum(r[1]==r[2] for r in accepted),len(accepted))
    for p in (Path(importlib.util.find_spec('sklearn').origin).parent/'datasets/images').glob('*.jpg'):
        print(p.name,rank(image_vector(p),labels,matrix))
if __name__=='__main__':
    evaluate(CANDIDATES,'nine')
    evaluate(ACTIVE,'active')
