import csv, random, re, zipfile, pathlib, concurrent.futures, requests, struct, zlib
from pathlib import Path
root=Path('visual_pilot')
root.mkdir(exist_ok=True)
url='https://github.com/kolon3d-prog/FabNet-3k/releases/download/1.0.0/FabNet-3k.zip'
offset=1671285719
def save(pair):
    name,item=pair
    path=root/name
    if path.exists():return
    start=item.header_offset+offset
    end=start+item.compress_size+1023
    r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=45)
    assert r.status_code==206
    pos=30+sum(struct.unpack_from('<HH',r.content,26))
    raw=r.content[pos:pos+item.compress_size]
    if item.compress_type==8:raw=zlib.decompress(raw,-15)
    assert zlib.crc32(raw)==item.CRC
    path.write_bytes(raw)
if __name__=='__main__':
    if not Path('legacy/fabnet_index.bin').exists():
        r=requests.get(url,headers={'Range':'bytes=1671285719-1673285718'},timeout=45)
        assert r.status_code==206
        Path('legacy/fabnet_index.bin').write_bytes(r.content)
    entries=zipfile.ZipFile('legacy/fabnet_index.bin').infolist()
    used={row[1] for row in csv.reader(open('evaluation/sources.csv',encoding='utf8'))}
    labels=['Denim','Lace','Velvet','Satin']
    rng=random.Random(72)
    pairs=[]
    for label in labels:
        choices=[i for i in entries if i.filename not in used and i.filename.endswith('.jpg') and [w for w in labels if w.lower() in re.findall('[a-z]+',i.filename.lower())]==[label]]
        print(label,len(choices))
        pairs.extend((f'{label}_{n:02}.jpg',i) for n,i in enumerate(rng.sample(choices,15)))
    with (root/'sources.csv').open('w',newline='',encoding='utf8') as f:
        csv.writer(f).writerows((name,i.filename) for name,i in pairs)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(save,pairs))
