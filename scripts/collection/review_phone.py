"""Stage selected originals for label review without predicting or training."""
import csv
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import requests
from PIL import Image, ImageOps, ImageDraw
from scipy.fft import dctn
from discover_phone import OUT as FIRST, HEADERS, PHASES
OUT = FIRST/'batch3' if '--batch3' in sys.argv else FIRST/'batch2' if '--batch2' in sys.argv else FIRST

def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    leads = {x['sha1'][:8]:x for p in sorted(FIRST.rglob('*.json')) for x in json.loads(p.read_text(encoding='utf8'))}
    existing = rows(PHASES/'phase1/manifest.csv')
    known = {x['sha256'] for x in existing}
    phashes = [int(x['phash'],16) for x in existing]
    paths = sorted((PHASES/'phase1/v5_review').glob('????????.jpg'))
    if OUT != FIRST:
        paths.extend(sorted(FIRST.glob('????????.jpg')))
    if OUT.name == 'batch3':
        paths.extend(sorted((FIRST/'batch2').glob('????????.jpg')))
    selected = [x for x in sys.argv[1:] if x not in ('--batch2','--batch3')]
    if selected == ['--restore']:
        selected = [r['sha1'][:8] for r in json.loads((OUT/'shortlist.json').read_text(encoding='utf8'))]
    for key in selected:
        x=leads[key]
        path=OUT/(key+'.jpg')
        if path.exists(): continue
        if urlsplit(x['url']).hostname!='upload.wikimedia.org' or x['size']>10485760:
            raise ValueError(key)
        try:
            resp=requests.get(x['url'],headers=HEADERS,timeout=40)
            resp.raise_for_status()
            data=resp.content
            if hashlib.sha1(data).hexdigest()!=x['sha1']: raise ValueError(key)
            with Image.open(BytesIO(data)) as im:
                if im.width*im.height>24000000: continue
                im.verify()
            path.write_bytes(data)
            print('Fetched',key,flush=True)
        except requests.RequestException as err:
            print(key,type(err).__name__,flush=True)
    files=sorted(OUT.glob('????????.jpg'))
    missing = set(selected) - {p.stem for p in files}
    if missing and '--restore' in sys.argv:
        raise RuntimeError(f'Incomplete download: {missing}')
    if missing:
        print('Unavailable originals:',sorted(missing))
    if OUT.name=='batch3' and '--restore' not in sys.argv:
        (OUT/'shortlist.json').write_text(json.dumps([leads[p.stem] for p in files],indent=2),encoding='utf8')
    sheet=Image.new('RGB',(900,235*max(1,(len(files)+3)//4)),'white')
    draw=ImageDraw.Draw(sheet)
    checks=[]
    for p in paths+files:
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as src:
            model=str(src.getexif().get(272,'')).rstrip('\x00').strip()
            im=ImageOps.exif_transpose(src).convert('RGB')
        v=dctn(np.asarray(im.convert('L').resize((32,32)),float),norm='ortho')[:8,:8].flatten()[1:]
        ph=int.from_bytes(np.packbits(v>np.median(v)).tobytes(),'big')
        if p in files:
            x=leads[p.stem]
            if hashlib.sha1(p.read_bytes()).hexdigest()!=x['sha1']: raise ValueError(p)
            distance=min((h^ph).bit_count() for h in phashes)
            if sha in known or distance<=6: print('Conflict',p)
            checks.append([p.name,sha,model,distance,x['device'],x['page'],x['artist'],x['license'],x['terms'],x['description']])
            i=files.index(p)
            pos=(i%4*225,i//4*235)
            sheet.paste(ImageOps.contain(im,(220,208)),pos)
            draw.text((pos[0],pos[1]+208),p.stem,fill='black')
        known.add(sha)
        phashes.append(ph)
    sheet.save(OUT/'sheet.jpg')
    with (OUT/'credits.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['file','sha256','exif_model','nearest_phash_distance','device','page','artist','license','terms','description'])
        w.writerows(checks)

if __name__=='__main__': main()
