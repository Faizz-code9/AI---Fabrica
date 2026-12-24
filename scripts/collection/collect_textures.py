from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import requests, csv
from PIL import Image
from io import BytesIO
dataset='Multimodal-Fatima/DTD_parition1_test'
root=Path('texture_check')
root.mkdir(exist_ok=True)
def collect(offset):
    response=requests.get('https://datasets-server.huggingface.co/rows',params=dict(dataset=dataset,config='default',split='test',offset=offset,length=4),timeout=40)
    response.raise_for_status()
    data=response.json()
    names=data['features'][1]['type']['names']
    result=[]
    for row in data['rows']:
        r=row['row']
        url=r['image']['src']
        assert urlparse(url).hostname.endswith('.huggingface.co')
        path=root/(str(row['row_idx'])+'.jpg')
        if not path.exists():
            res=requests.get(url,timeout=45)
            res.raise_for_status()
            Image.open(BytesIO(res.content)).verify()
            path.write_bytes(res.content)
        result.append((path.name,names[r['label']],r['id']))
    return result
with ThreadPoolExecutor(4) as pool, (root/'sources.csv').open('w',newline='',encoding='utf8') as f:
    for batch in pool.map(collect,[40,320,800,840,1000,1760]):
        csv.writer(f).writerows(batch)
        print([item[1] for item in batch])
