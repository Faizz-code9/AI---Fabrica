from pathlib import Path
import csv, random, re, zipfile, concurrent.futures
import sample_visual as source

root=Path('expanded')
source.root=root
root.mkdir(exist_ok=True)
tags=['corduroy','fleece','mesh','chiffon','knit']
used={row[1] for folder in ['evaluation','visual_pilot'] for row in csv.reader(open(folder+'/sources.csv',encoding='utf8'))}
pairs=[]
rng=random.Random(2026)
entries=zipfile.ZipFile('legacy/fabnet_index.bin').infolist()
for tag in tags:
    choices=[]
    for i in entries:
        words=set(re.findall('[a-z]+',i.filename.lower()))
        if i.filename not in used and 'jpg' in words and words.intersection(tags+['lace','velvet','denim','satin'])=={tag}:
            choices.append(i)
    print(tag,len(choices))
    label='Knitted' if tag=='knit' else tag.title()
    pairs.extend((f'{label}_{n:02}.jpg',i) for n,i in enumerate(rng.sample(choices,min(15,len(choices)))))
with (root/'sources.csv').open('w',newline='',encoding='utf8') as f:
    csv.writer(f).writerows((name,i.filename) for name,i in pairs)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(source.save,pairs))
