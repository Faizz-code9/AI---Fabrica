import csv
from pathlib import Path
from fashionclip import image_vector
from screening import build,rank,ACTIVE,quality
import numpy as np
for folder in ['texture_check','holdout']:
    out=Path('experiment/clip')/folder
    out.mkdir(exist_ok=True,parents=True)
    matrix=build(ACTIVE)
    with open(out/'predictions.csv','w',newline='') as f:
        w=csv.writer(f)
        for p in sorted(Path(folder).glob('*.jpg')):
            dest=out/(p.stem+'.npy')
            if not dest.exists():np.save(dest,image_vector(p))
            matches,warning=rank(np.load(dest),ACTIVE,matrix)
            w.writerow([p.name,matches[0],quality(p) or warning])
    print(folder,len(list(out.glob('*.npy'))))
