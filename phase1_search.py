import requests,time,json
from pathlib import Path
root=Path('phase1/open')
root.mkdir(exist_ok=True)
for q in ['denim texture','lace fabric','velvet fabric','satin fabric','denim jeans','lace texture']:
    out=root/(q.replace(' ','_')+'.json')
    if not out.exists():
        r=requests.get('https://api.openverse.org/v1/images/',params=dict(q=q,license='cc0,by',page_size=20),headers={'User-Agent':'TextileLoopResearch/1.0 (education)'},timeout=25)
        if not r.ok:print(r.status_code,r.text[:100]);continue
        out.write_bytes(r.content)
        time.sleep(1)
    data=json.loads(out.read_bytes())['results']
    print(q,len(data),[(x['title'][:38],x['source']) for x in data[:4]])

