"""Freeze a fresh FabNet screen before fitting any classifier."""
import csv,zipfile,random,re,concurrent.futures,time
from pathlib import Path
import sample_visual as src
src.root=Path('holdout')
src.root.mkdir(exist_ok=True)
used={r[1] for folder in ('evaluation','expanded','visual_pilot') for r in csv.reader(open(folder+'/sources.csv',encoding='utf8'))}
tags='denim lace velvet satin knit fleece mesh corduroy chiffon'.split()
rng=random.Random(814)
pairs=[]
for tag in tags:
    choices=[i for i in zipfile.ZipFile('legacy/fabnet_index.bin').infolist()
             if i.filename not in used and i.filename.endswith('.jpg')
             and set(re.findall('[a-z]+',i.filename.lower())).intersection(tags)=={tag}]
    label='Knitted' if tag=='knit' else tag.title()
    pairs.extend((f'{label}_{j:02}.jpg',i) for j,i in enumerate(rng.sample(choices,min(12,len(choices)))))
    print(label,len(choices))
with open('holdout/sources.csv','w',newline='',encoding='utf8') as f:
    csv.writer(f).writerows((name,i.filename) for name,i in pairs)
def download(pair):
    for delay in [0,2,5]:
        try:
            time.sleep(delay)
            src.save(pair)
            return
        except Exception as e:
            if delay==5:print(pair[0],type(e).__name__)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(download,pairs))
