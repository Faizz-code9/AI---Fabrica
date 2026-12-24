"""Check phone-image handling without using accounts or collecting user data."""
from pathlib import Path
import tempfile,os,csv,json,hashlib,collections
from fastapi import HTTPException
root=Path('phone_test/mendeley')
with tempfile.TemporaryDirectory() as scratch:
    os.environ['LOCALAPPDATA']=scratch
    from server import analyze
    hashes=set()
    counts=collections.Counter()
    with (root/'results.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','suggestion','warning'])
        for item in json.loads((root/'manifest.json').read_text()):
            data=(root/(item['id']+'.jpg')).read_bytes()
            digest=hashlib.sha256(data).hexdigest()
            assert digest==item['content_details']['sha256_hash']
            if digest in hashes:continue
            hashes.add(digest)
            try:
                out=analyze(data)
                choice=next(iter(out['matches']),'')
                warning=out['warning']
            except HTTPException as e:
                choice,warning='',e.detail
            counts[choice or warning]+=1
            w.writerow([item['id'],choice,warning])
    print(counts)
