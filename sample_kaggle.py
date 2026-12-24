import json,requests,random,concurrent.futures
from pathlib import Path
from PIL import Image
from io import BytesIO
root=Path('phone_test/kaggle')
root.mkdir(exist_ok=True)
files=sorted(set(json.load(open('experiment/kaggle_files.json'))))
rng=random.Random(49)
selected=[]
for label,n in [('denim',20),('cord',8),('fleece',8),('canvas',8)]:
 selected.extend(rng.sample([p for p in files if '/'+label+'/' in p and p.lower().endswith('.jpg')],n))
(root/'manifest.json').write_text(json.dumps(selected,indent=2))
def fetch(name):
 path=root/(name.split('/')[1]+'_'+Path(name).name)
 if path.exists():return
 r=requests.get('https://api.kaggle.com/v1/datasets/download/fabricclassbd/fabric-classification?fileName='+requests.utils.quote(name,safe=''),timeout=45)
 if not r.content.startswith(b'\xff\xd8'):return (r.status_code,r.content[:22])
 Image.open(BytesIO(r.content)).verify()
 path.write_bytes(r.content)
print(fetch(selected[0]),flush=True)
if list(root.glob('*.jpg')):
 with concurrent.futures.ThreadPoolExecutor(5) as pool:print(list(pool.map(fetch,selected)))

