from pathlib import Path
from io import BytesIO
from PIL import Image,ImageOps
import numpy as np
import time,json,csv,hashlib,collections
from fashionclip import image_vector
from screening import studio_rank,quality,ACTIVE,build
root=Path('phone_test/kaggle')
mat=build(ACTIVE)
seen=set()
summary=collections.Counter()
def analyze(path):
    warning=quality(path)
    if warning:return ['Withheld','Withheld',warning]
    main=image_vector(path)
    single,w=studio_rank(main,ACTIVE,mat)
    with Image.open(path) as image:
        frame=ImageOps.exif_transpose(image).convert('RGB')
        width,height=frame.size
        size=min(width,height)//2
        vectors=[main]
        for cx in (width//3,2*width//3):
            x,y=cx-size//2,(height-size)//2
            tile=frame.crop((x,y,x+size,y+size)).resize((224,224),Image.Resampling.BICUBIC)
            buf=BytesIO()
            tile.save(buf,format='PNG')
            vectors.append(image_vector(buf))
    average=np.mean(vectors,axis=0)
    multi,_=studio_rank(average/np.linalg.norm(average),ACTIVE,mat)
    return [single[0] if single else 'Withheld',multi[0] if multi else 'Withheld',w]
with (root/'comparison.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['file','source_label','single','three_views','single_warning'])
    deadline=time.monotonic()+240
    for name in json.loads((root/'manifest.json').read_text()):
        p=root/(name.split('/')[1]+'_'+Path(name).name)
        while not p.exists() and time.monotonic()<deadline:time.sleep(1)
        if not p.exists():continue
        digest=hashlib.sha256(p.read_bytes()).digest()
        if digest in seen:continue
        seen.add(digest)
        label=p.name.split('_')[0]
        a,b,reason=analyze(p)
        writer.writerow([p.name,label,a,b,reason]);f.flush()
        summary[label,a,b]+=1
print(len(seen),summary)
