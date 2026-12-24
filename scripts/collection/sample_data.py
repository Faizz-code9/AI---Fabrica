import io,requests,zipfile,collections
url='https://github.com/kolon3d-prog/FabNet-3k/releases/download/1.0.0/FabNet-3k.zip'
offset=1671285719
def fetch(a,b):
 r=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=40)
 assert r.status_code==206 and len(r.content)==b-a+1,r.status_code
 return r.content
if __name__=='__main__':
 z=zipfile.ZipFile(io.BytesIO(fetch(offset,1673285718)))
 print(z.namelist()[:4],z.namelist()[-4:],z.infolist()[0].header_offset)
 print(collections.Counter(i.rsplit('/',1)[0] for i in z.namelist()).most_common(14))
import concurrent.futures, random, pathlib, zlib, struct, csv
root=pathlib.Path('evaluation')
root.mkdir(exist_ok=True)
def save(pair):
 name,i=pair
 path=root/name
 if path.exists():return
 start=i.header_offset+offset
 data=fetch(start,start+i.compress_size+1023)
 pos=30+sum(struct.unpack_from('<HH',data,26))
 raw=data[pos:pos+i.compress_size]
 if i.compress_type==8:raw=zlib.decompress(raw,-15)
 assert zlib.crc32(raw)==i.CRC
 path.write_bytes(raw)
items=[]
rng=random.Random(42)
for label in ['Cotton','Polyester','Silk','Wool']:
 candidates=[i for i in z.infolist() if i.filename.startswith(label+'/') and i.filename.lower().endswith('.jpg') and label.lower() in i.filename.split('/')[-1].lower()]
 print(label,len(candidates))
 items.extend((f'{label}_{n:02}.jpg',i) for n,i in enumerate(rng.sample(candidates,15)))
with (root/'sources.csv').open('w',newline='',encoding='utf8') as f:
 csv.writer(f).writerows((name,i.filename) for name,i in items)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 list(pool.map(save,items))
