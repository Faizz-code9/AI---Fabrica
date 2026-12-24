"""Build version 3 of the local pilot manifest with strict schema and preprocessing audit. No training or image rewriting."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, json, re, hashlib, random, zipfile, zlib, io
from PIL import Image, ImageOps
import numpy as np
from scipy.fft import dctn
from sklearn.model_selection import GroupShuffleSplit

base=Path('phase1')
def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
def write(name,header,values):
    with (base/name).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(header);w.writerows(values)
def sha(b):return hashlib.sha256(b).hexdigest()
sources={s[0]:s for s in read(base/'source_register.csv')[1:]}
active=['Denim','Lace','Satin','Velvet']
tags=active+['Other']
records=[]
hashes=[]
def quality_flag(im):
    if min(im.size)<150:
        return 'Image too small. Take a closer, higher-resolution photo.'
    gray=np.asarray(ImageOps.fit(im.convert('L'),(224,224)),dtype=float)
    if gray.mean()<18 or gray.mean()>242:
        return 'Very dark or bright image. Try even lighting.'
    center=gray[1:-1,1:-1]
    lap=4*center-gray[2:,1:-1]-gray[:-2,1:-1]-gray[1:-1,2:]-gray[1:-1,:-2]
    if lap.var()<4:
        return 'Little visible detail. Refocus on a textured area.'
    return ''

def add(p,src,original,tag,group,reason='',device='unknown',checksum='local only'):
    info=sources[src]
    data=p.read_bytes()
    file_sha=sha(data)
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        color_mode=im.mode
        exif=im.getexif()
        exif_ori=int(exif.get(274,1)) if exif else 1
        oriented=ImageOps.exif_transpose(im)
        w,h=oriented.size
        q_warn=quality_flag(oriented)
        a=np.asarray(oriented.convert('L').resize((32,32)),float)
    vals=dctn(a,norm='ortho')[:8,:8].flatten()[1:]
    ph=int.from_bytes(np.packbits(vals>np.median(vals)).tobytes(),'big')
    hashes.append(ph)
    if not reason and min(w,h)<150:reason='below app dimensions'
    aspect=round(max(w,h)/max(1,min(w,h)),2)
    records.append(dict(image_id='tl_'+file_sha[:12],path=p.as_posix(),source=src,original_id=original,source_label=tag,
        label=tag if tag in active else 'Other',group=group,reason=reason,license=info[4],capture=info[7],
        device=device,sha256=file_sha,phash=f'{ph:016x}',near_dup_group='',size=f'{w}x{h}',
        color_mode=color_mode,exif_orientation=exif_ori,aspect_ratio=aspect,app_quality_warning=q_warn,
        integrity=checksum))
def diagnostic(p,src,ref,label,device='unknown',check='local only'):
    add(p,src,ref,label,'diagnostic:'+str(p),'historical diagnostic',device,check)

for n,tag,ref in read('texture_check/sources.csv'):diagnostic(Path('texture_check')/n,'DTD',ref,tag)
for ref in json.loads(Path('phone_test/kaggle/manifest.json').read_text()):
    label=ref.split('/')[1]
    diagnostic(Path('phone_test/kaggle')/(label+'_'+Path(ref).name),'Kaggle',ref,label,'Galaxy A34')
for item in json.loads(Path('phone_test/mendeley/manifest.json').read_text()):
    p=Path('phone_test/mendeley')/(item['id']+'.jpg')
    assert sha(p.read_bytes())==item['content_details']['sha256_hash']
    diagnostic(p,'Spot',item['filename'],'unlabelled','Samsung model unknown','SHA verified')

zipindex=zipfile.ZipFile('legacy/fabnet_index.bin')
families=['featherwale','reverie collection','soft rayon','micro velvet','stretch satin','printed guipure',
'crushed velvet','gavia','stretch mesh','stretch cotton corduroy','sherpa','chantilly','cotton crochet',
'heavyweight cotton','crepe back','duchesse','solid polyester satin','polyester satin -','cotton denim twill',
'metallic velvet','silk chiffon','no pill','minky fleece','italian fall tones','loopy striped','denim twill',
'polyester satin','stretch floral lace','duchess satin','hammered polyester','ribbed recycled','cotton lace']
for folder in ['evaluation','holdout','visual_pilot','expanded','phase1/fabnet']:
    for name,s in read(folder+'/sources.csv'):
        p=Path(folder)/name
        assert zlib.crc32(p.read_bytes())==zipindex.getinfo(s).CRC,p
        reason=''
        if folder in ('holdout','evaluation'):reason='historical diagnostic'
        elif p.stem in ('Denim_13','Lace_10','Lace_14','Satin_10','Satin_14','Fleece_06','Satin_04','Lace_03','Fleece_04','Fleece_08','Satin_002') or '-like' in s.lower():
            reason='mixed surface, imitation, colour or backing'
        group=next((k for k in families if k in s.lower()),s.split('/')[-1])
        add(p,'FabNet',s,name.split('_')[0],'fab:'+group,reason,checksum='CRC verified')
for n,title,artist,url,lic,asset,key in read(base/'open/credits.csv'):
    assert 'licenses/by/2.0' in lic
    reason='uncertain texture or composite' if n in ['Lace_00.jpg','Lace_01.jpg','Lace_11.jpg','Velvet_12.jpg'] else ''
    add(base/'open'/n,'Flickr',key,n.split('_')[0],'flickr:'+artist,reason)
for p in sorted((base/'met').glob('*.jpg')):
    d=json.loads(p.with_suffix('.json').read_text())
    assert d['isPublicDomain'] and 'lace' in d['medium'].lower()
    reason='small motif or ambiguous texture' if d['objectID'] in [13679,218740,222483,222484,226406] else ''
    add(p,'Met',d['objectURL'],'Lace','met:'+d['medium'],reason)
outer=zipfile.ZipFile(base/'textileclass/source.zip')
z=zipfile.ZipFile(io.BytesIO(outer.read(next(n for n in outer.namelist() if n.endswith('.zip')))))
representatives=set(json.loads((base/'review-tc.json').read_text()))
for n,s in read(base/'textileclass/sources.csv'):
    p=base/'textileclass'/n
    assert zlib.crc32(p.read_bytes())==z.getinfo(s).CRC
    date=re.sub('[^0-9]','',Path(s).name)[:8]
    idx=int(p.stem.split('_')[1])
    reason=''
    if not s.startswith('train/'):reason='publisher reserve'
    elif n not in representatives:reason='additional augmented view'
    elif 441<=idx<=462 or idx in [597,618,630,636,642,669,690,840,888]:reason='prominent trim, label or unclear surface'
    add(p,'TC7',s,'Denim','tc:'+date,reason,checksum='CRC verified')

tc_other_keep=set(json.loads((base/'tc7_other_curated.json').read_text(encoding='utf8'))['keep'])
for row in list(csv.DictReader((base/'tc7_other'/'sources.csv').open(encoding='utf-8-sig'))):
    p=base/'tc7_other'/row['file']
    if not p.exists():continue
    assert zlib.crc32(p.read_bytes())==z.getinfo(row['member']).CRC
    date=re.sub('[^0-9]','',Path(row['member']).name)[:8]
    reason='' if row['file'] in tc_other_keep else 'tc7 other visual screen rejected'
    # Prefix group with tc_other: so TC7 Other stays strictly in train alongside TC7 Denim.
    add(p,'TC7',row['member'],'Other',f"tc_other:{row['tc7_class'].replace(' ','')}:{date}",reason,checksum='CRC verified')

wm_curated=json.loads((base/'wikimedia_curated.json').read_text(encoding='utf8'))
for wm_folder in ('wikimedia','wikimedia_t2'):
    credits_file=base/wm_folder/'credits.csv'
    if not credits_file.exists():continue
    keep_set={fn for files in wm_curated.get(wm_folder,{}).values() for fn in files}
    for row in list(csv.DictReader(credits_file.open(encoding='utf-8-sig'))):
        p=base/wm_folder/row['file']
        if not p.exists():continue
        reason='' if row['file'] in keep_set else 'wikimedia visual screen rejected'
        artist_key=re.sub(r'\s+',' ',row['artist']).strip().casefold()[:40] or 'unknown'
        # Avoid lumping unrelated unknown-author uploads into one group.
        if artist_key in ('unknown','unknown author','unknown author unknown author'):
            group=f'wm:unknown:{wm_folder}_{p.stem}'
        else:
            group='wm:'+artist_key
        # Group by uploader/artist so multiple shots of the same fabric/session stay together.
        add(p,'Wikimedia',row['page_url'],row['label'],group,reason,
            device=row['device'],checksum=row['integrity'])
        records[-1]['license']=row['license']
        records[-1]['capture']=row['capture']

# Conservative candidate comparison against all diagnostic and publisher-held files.
exact={}
pairs=[]
order=sorted(range(len(records)),key=lambda i: (records[i]['reason'] not in ['historical diagnostic','publisher reserve'],bool(records[i]['reason'])))
kept=[]
for i in order:
    row=records[i]
    protected=row['reason'] in ('historical diagnostic','publisher reserve')
    key=row['sha256']
    if key in exact:
        pairs.append([row['path'],exact[key],'exact',0])
        if not row['reason']:row['reason']='duplicate bytes'
    elif protected or not row['reason']:exact[key]=row['path']
    if row['reason'] and not protected:continue
    if not protected:
        for j in kept:
            dist=(hashes[i]^hashes[j]).bit_count()
            if dist<=6:
                pairs.append([row['path'],records[j]['path'],'perceptual',dist])
                row['reason']='perceptual match held for review'
                break
    if protected or not row['reason']:kept.append(i)
write('overlap.csv',['file','match','kind','distance'],pairs)
# Populate deterministic near_dup_group IDs via union-find over overlap.csv pairs.
parent={}
def find(x):
    while parent.setdefault(x,x)!=x:
        parent[x]=parent[parent[x]]
        x=parent[x]
    return x
for a,b,_,_ in pairs:
    ra,rb=find(a),find(b)
    if ra!=rb:parent[rb]=ra
comp_members=defaultdict(list)
for node in parent:
    comp_members[find(node)].append(node)
nd_map={}
for idx,comp in enumerate(sorted(comp_members.values(),key=lambda vs:sorted(vs)[0]),1):
    gid=f'nd_{idx:03d}'
    for node in comp:nd_map[node]=gid
for r in records:
    r['near_dup_group']=nd_map.get(r['path'],'none')
pilot=[r for r in records if not r['reason']]
# Keep the entire externally augmented TC7 set in training. Do not count it as evaluation.
pool=[r for r in pilot if r['label']!='Denim' and not r['group'].startswith('tc_other:')]
def split(items,part):
    best=None
    for a,b in GroupShuffleSplit(600,test_size=part,random_state=1024).split(items,groups=[r['group'] for r in items]):
        score=0
        for label in tags[1:]:
            m=sum(x['label']==label for x in items)
            n=sum(items[i]['label']==label for i in b)
            score+=abs(n/max(1,m)-part)+(100 if min(n,m-n)<3 else 0)
        if best is None or score<best[0]:best=(score,a,b)
    return [[items[i] for i in ids] for ids in best[1:]]
rest,test=split(pool,.15)
train,val=split(rest,.15/.85)
for r in pilot:
    if r['group'].startswith('tc_other:'):
        train.append(r)
    elif r['label']=='Denim':
        if r['source']=='Flickr':test.append(r)
        elif r['source']=='FabNet' and r['group']!='fab:cotton denim twill':val.append(r)
        elif r['source']=='Wikimedia':
            # Keep deterministic artist-grouped split for Wikimedia Denim across train/val/test.
            h=int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%10
            if h<2:test.append(r)
            elif h<4:val.append(r)
            else:train.append(r)
        else:train.append(r)
# Each class receives equal mass. Within each class dampen very large groups.
mass=Counter()
freq=Counter((r['label'],r['group']) for r in train)
for r in train:mass[r['label']]+=freq[r['label'],r['group']]**-0.5
for r in records:
    r['split']='diagnostic' if r['reason']=='historical diagnostic' else 'excluded'
    r['train_weight']=0
    r['status']='excluded' if r['reason'] else 'pilot'
    if r['reason']:r['label']=''
for name,part in [('train',train),('validation',val),('pilot_test',test)]:
    for r in part:
        r['split']=name
        if name=='train':
            r['train_weight']=round(len(train)/len(tags)/mass[r['label']]/freq[r['label'],r['group']]**0.5,8)
    print(name,len(part),Counter(r['label'] for r in part))
    assert set(r['label'] for r in part)==set(tags)
for field in ['group','sha256']:
    assert len({r[field] for r in pilot})==sum(len({r[field] for r in part}) for part in (train,val,test))
write('manifest.csv',records[0].keys(),[r.values() for r in records])
write('coverage.csv',['split','source','capture','label','files','groups','physical_items'],
      [[*key,len(part),len({r['group'] for r in part}),'unknown'] for key in sorted({(r['split'],r['source'],r['capture'],r['label']) for r in pilot})
       for part in [[r for r in pilot if (r['split'],r['source'],r['capture'],r['label'])==key]]])
print(len(records),len(pilot),Counter(r['reason'] for r in records),Counter(r['source'] for r in pilot))
digest=sha((base/'manifest.csv').read_bytes())
print('Manifest SHA256',digest)
(base/'manifest.sha256').write_text(digest+'  manifest.csv'+chr(10))
write('exclusions.csv',['reason','files'],sorted(Counter(r['reason'] for r in records if r['reason']).items()))
for name in ['train','validation','pilot_test']:
    write(name+'.csv', ['path','label','group','train_weight'],[[r[k] for k in ('path','label','group','train_weight')] for r in pilot if r['split']==name])

