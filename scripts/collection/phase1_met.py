import requests,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from io import BytesIO
base='https://collectionapi.metmuseum.org/public/collection/'
root=Path('phase1/met')
root.mkdir(exist_ok=True)
def fetch(i):
 try:
    p=root/f'Lace_{i}.jpg'
    if p.exists():return
    d=requests.get(base+'v1/objects/'+str(i),timeout=18).json()
    if not d['isPublicDomain'] or not d['primaryImageSmall']:return
    if not re.search(r'lace',d['medium'],re.I) or re.search('bracelet|necklace|painting|photograph|lacemak|lace mak|print|engraving|lithograph|drawing',d['title']+' '+d['medium'],re.I):return
    if not d['primaryImageSmall'].startswith('https://images.metmuseum.org/'):return
    r=requests.get(d['primaryImageSmall'],timeout=20)
    r.raise_for_status()
    Image.open(BytesIO(r.content)).verify()
    p.with_suffix('.json').write_text(json.dumps({k:d[k] for k in ('title','objectURL','objectID','medium','primaryImageSmall','isPublicDomain','accessionNumber','creditLine')}))
    p.write_bytes(r.content)
 except Exception as e:print(i,type(e).__name__)
ids=requests.get(base+'v1.1/search?q=lace&title=true&hasImages=true&limit=100').json()['objectIDs']
with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,ids))
print('met',len(list(root.glob('*.jpg'))))
