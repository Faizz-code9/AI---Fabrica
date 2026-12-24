import json,csv,requests,concurrent.futures
from pathlib import Path
from PIL import Image
from io import BytesIO
from urllib.parse import urlparse
root=Path('phase1/open')
data=[]
for query,ids in [('denim_texture',range(20)),('lace_fabric',[0,1,3,4,5,6,7,8,9,11,12]),('velvet_fabric',[0,1,3,4,5,6,12]),('satin_fabric',range(20))]:
    p=root/(query+'.json')
    if not p.exists():continue
    for n,i in enumerate(json.loads(p.read_bytes())['results']):
        if n not in ids or i['license'] not in ['cc0','by'] or i.get('mature'):continue
        if query=='satin_fabric' and 'satin' not in i['title'].lower():continue
        if urlparse(i['url']).hostname not in ['images.rawpixel.com','live.staticflickr.com','upload.wikimedia.org']:continue
        data.append([query.split('_')[0].title()+f'_{n:02}.jpg']+[i.get(k) for k in ('title','creator','foreign_landing_url','license_url','url','id')])
def get(row):
    p=root/row[0]
    if p.exists():return
    try:
        r=requests.get(row[5],timeout=20)
        r.raise_for_status()
        im=Image.open(BytesIO(r.content));im.verify()
        if im.format=='JPEG':p.write_bytes(r.content)
    except Exception as e:print(row[0],type(e).__name__)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(get,data))
with (root/'credits.csv').open('w',newline='',encoding='utf8') as f:
    csv.writer(f).writerows([row for row in data if (root/row[0]).exists()])
print(len(data),len(list(root.glob('*.jpg'))))
