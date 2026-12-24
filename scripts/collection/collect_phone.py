import requests
u='https://data.mendeley.com/public-api/datasets/6574nhzm8x'
headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'}
folders=requests.get(u+'/folders/1').json()
folder='6fe82d71-2d01-44a8-9118-ea6a256e26df'
files=requests.get(u+'/files?folder_id='+folder+'&version=1&$start=0&$limit=1000',headers=headers).json()
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, random, json
root=Path('phone_test/mendeley')
root.mkdir(exist_ok=True)
meta=requests.get(u+'?version=1',headers=headers).json()
(root/'credit.json').write_text(json.dumps({k:meta[k] for k in ('name','doi','data_licence','contributors')},indent=2))
chosen=random.Random(91).sample(sorted([i for i in files if i['filename'].endswith('.jpg')],key=lambda i:i['id']),30)
(root/'manifest.json').write_text(json.dumps(chosen,indent=2))
import io,zipfile,zlib,struct
archive='https://data.mendeley.com/public-api/zip/6574nhzm8x/download/1'
def part(a,b):
    with requests.get(archive,headers={'Range':f'bytes={a}-{b}'},stream=True,timeout=50) as r:
        assert r.status_code==206
        return r.content
offset=939581889
z=zipfile.ZipFile(io.BytesIO(part(offset,941581888)))
index={i.filename.split('/')[-1]:i for i in z.filelist if '/Orginal/test/' in i.filename}
def fetch(f):
    item=index[f['filename']]
    path=root/(f['id']+'.jpg')
    start=item.header_offset+offset
    if path.exists():return
    for _ in range(2):
        try:
            data=part(start,start+item.compress_size+1023)
            pos=30+sum(struct.unpack_from('<HH',data,26))
            raw=data[pos:pos+item.compress_size]
            if item.compress_type==8:raw=zlib.decompress(raw,-15)
            assert hashlib.sha256(raw).hexdigest()==f['content_details']['sha256_hash']
            path.write_bytes(raw)
            return
        except Exception as e:print(type(e).__name__)
with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,chosen))
print(len(list(root.glob('*.jpg'))))
