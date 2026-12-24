import csv, zipfile, random, re, concurrent.futures, time
from pathlib import Path
import sample_visual as src
src.root=Path('phase1/fabnet')
src.root.mkdir(exist_ok=True)
used={r[1].split('/')[-1] for folder in ('evaluation','expanded','visual_pilot','holdout') for r in csv.reader(open(folder+'/sources.csv',encoding='utf8'))}
tags='denim lace velvet satin knit fleece mesh corduroy chiffon'.split()
pairs=[]
rng=random.Random(108)
for tag,limit in [('velvet',30),('satin',36),('chiffon',15),('knit',12),('fleece',10)]:
    choices=[]
    for i in zipfile.ZipFile('legacy/fabnet_index.bin').infolist():
        n=i.filename.split('/')[-1].lower()
        if not n.endswith('.jpg') or i.filename.split('/')[-1] in used:continue
        if set(re.findall('[a-z]+',n)).intersection(tags)!={tag}:continue
        if re.search('like|faced|satin face|organza|backing|printed knit|jacquard|print|denim blue|reverie|gavia|featherwale|micro velvet|soft rayon|duchesse|crepe back|pleated stretch',n):continue
        used.add(i.filename.split('/')[-1])
        choices.append(i)
    print(tag,len(choices))
    pairs.extend((f'{tag.title()}_{j:03}.jpg',i) for j,i in enumerate(rng.sample(choices,min(limit,len(choices)))))
with (src.root/'sources.csv').open('w',newline='',encoding='utf8') as f:
    csv.writer(f).writerows((n,i.filename) for n,i in pairs)
def get(pair):
    for delay in (0,3):
        try:
            time.sleep(delay)
            src.save(pair)
            return
        except Exception as e:
            if delay:print(pair[0],type(e).__name__)
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(get,pairs))
