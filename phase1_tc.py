from pathlib import Path
import requests,zipfile,io,collections,csv
root=Path('phase1/textileclass')
root.mkdir(exist_ok=True)
p=root/'source.zip'
if not p.exists():
    r=requests.get('https://data.mendeley.com/public-api/zip/m2h53zr39s/download/1',timeout=90)
    r.raise_for_status()
    assert len(r.content)==56065999
    p.write_bytes(r.content)
outer=zipfile.ZipFile(p)
z=zipfile.ZipFile(io.BytesIO(outer.read(next(n for n in outer.namelist() if n.endswith('.zip')))))
print(collections.Counter(n.rsplit('/',1)[0] for n in z.namelist()).most_common(24))
print(z.namelist()[:4])
rows=[]
for n in sorted(z.namelist()):
    if 'denim' in n.lower().split('/')[:-1] and n.lower().endswith(('.jpg','.jpeg','.png')):
        name=f'Denim_{len(rows):04}.jpg'
        (root/name).write_bytes(z.read(n))
        rows.append((name,n))
with (root/'sources.csv').open('w',newline='',encoding='utf8') as f:csv.writer(f).writerows(rows)
print(len(rows))
