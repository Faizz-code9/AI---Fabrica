import numpy as np,csv
from screening import ACTIVE,build,quality,studio_rank
from pathlib import Path
from collections import Counter
mat=build(ACTIVE)
for folder in ('holdout','texture_check'):
    counts=Counter()
    source='experiment/results.csv' if folder=='holdout' else 'texture_check/sources.csv'
    rows=list(csv.reader(open(source,encoding='utf8')))
    with open('experiment/'+folder+'_live.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['image','tag','first','warning'])
        for name,tag,*_ in rows[int(folder=='holdout'):]:
            p=Path(folder)/name
            v=np.load(Path('experiment/clip')/folder/(p.stem+'.npy'))
            choices,warning=studio_rank(v,ACTIVE,mat)
            warning=quality(p) or warning
            output='Other' if warning else choices[0]
            counts[(tag,output)]+=1
            writer.writerow([name,tag,output,warning])
    print(folder,counts)
