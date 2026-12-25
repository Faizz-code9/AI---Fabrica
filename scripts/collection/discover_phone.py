"""Search Commons for new phone captures. Metadata leads only until reviewed."""
import csv
import json
import time
import sys
from pathlib import Path
import requests
from phase1_wm_targeted import API, HEADERS, OPEN_LIC_RE, BAD_LIC_RE, PHONE_RE, strip_html

PHASES = Path(__file__).resolve().parents[2]/'phases'
OUT = PHASES/'phase3/phone_review'
QUERIES = {
    'Satin':['"satin fabric" OR "silk satin" OR "satin cloth"', '"satin ribbon" OR "satin weave" OR "satin textile"', 'intitle:satin -stitch -bird -car -dress -guitar', '"atlas kumaş" OR "атласная ткань" OR "kain satin" OR "satin de soie"'],
    'Velvet':['"velvet fabric" OR "velvet cloth" OR "velvet texture"', '"velvet textile" OR "velvet curtains" OR "velvet curtain"', 'intitle:velvet -cake -red_velvet -band -plant -worm -ant -flower -bird -underground', '"tissu velours" OR "samtstoff" OR "бархат ткань" OR "kadife kumaş"'],
    'Lace':['"lace trim" OR "lace fabric" OR "lace textile"','intitle:dentelle OR intitle:merletto OR intitle:koronka','intitle:lace incategory:"Bobbin lace" OR intitle:guipure'],
    'Denim':['"denim fabric" OR "denim texture" OR "denim jeans"','intitle:jeans pocket OR intitle:denim detail'],
    'Other':['"chiffon fabric" OR "chiffon scarf" OR "chiffon saree"', '"corduroy fabric" OR "fleece fabric" OR "terry towel"','"knitted fabric" OR "crochet texture" OR "knitting swatch"'],
}

CATEGORIES = {
    'Lace':['Tatting','Bruges lace','Irish crochet','Lace doilies','Lace samples','Binche lace'],
    'Denim':['Jeans pockets','Jeans','Ripped jeans','Blue jeans'],
    'Other':['Knitted fabrics','Crocheted doilies','Crochet stitches','Knitting stitches','Towels','Burlap'],
    'Satin':['Satin ribbons','Satin dresses','Satin fabrics'],
    'Velvet':['Velvet curtains','Velvet dresses','Velvet fabrics'],
}

REGIONAL = {
    'Lace':['Pag lace','Idrija lace','Lepoglava lace','Lacemaking in Croatia',
            'Oya (lace)','Battenberg lace','Tenerife lace','Maltese lace',
            'Venetian lace','Alençon lace','Bobbin lace from Belgium','Lace from Burano',
            'Lace from France','Lace from Italy','Lace from Poland','Lace from Croatia'],
    'Denim':['Denim textures','Denim jackets','Denim skirts','Denim shorts','Selvedge denim','Raw denim'],
    'Satin':['Satin','Satin weave','Silk satin','Satin shoes','Satin by color'],
    'Velvet':['Velvet','Red velvet','Velvet by color','Velvet textiles','Silk velvet'],
}

TEXTILES = {
    'Denim':['Denim','Denim jeans','Denim clothing','Jeans by brand','Levi’s jeans','Jeans jackets','Jeans shorts','Jeans skirts'],
    'Satin':['Satin (fabric)','Satin textiles','Satin ribbons by color','Satin clothing','Duchess satin'],
    'Velvet':['Velvet (fabric)','Velvet clothing','Velvet fabric','Velvet upholstery','Velvet cushions','Velour'],
    'Other':['Chiffon (fabric)','Chiffon','Chiffon dresses','Corduroy','Corduroy trousers','Terrycloth','Fleece (fabric)','Polar fleece','Waffle fabric','Rib knitting','Stockinette stitch','Garter stitch'],
    'Lace':['Crochet lace','Bobbin lace','Needle lace','Lace-making','Doilies','Torchon lace','Lace borders','Lace from Spain','Lace from Portugal','Lace from Slovenia'],
}

def main():
    OUT.mkdir(exist_ok=True)
    old = set()
    for group in ('wikimedia','wikimedia_t2'):
        with open(PHASES/f'phase1/{group}/credits.csv',encoding='utf-8-sig') as f:
            old.update(r['title'] for r in csv.DictReader(f))
    session = requests.Session()
    session.headers.update(HEADERS)
    regional = '--regional' in sys.argv
    textiles = '--textiles' in sys.argv
    categories = '--categories' in sys.argv or regional or textiles
    for label, queries in (TEXTILES if textiles else REGIONAL if regional else CATEGORIES if categories else QUERIES).items():
        for i,q in enumerate(queries):
            dest=OUT/('textiles' if textiles else 'regional' if regional else 'cat_' if categories else '')/f'{label}_{i}.json'
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                continue
            params=dict(action='query',generator='search',gsrnamespace=6,gsrsearch=q,gsrlimit=25,
                        prop='imageinfo',iiprop='metadata|extmetadata|url|sha1|size|mime',
                        iiextmetadatafilter='LicenseShortName|LicenseUrl|Artist|ImageDescription',format='json')
            if categories:
                for key in ('gsrnamespace','gsrsearch','gsrlimit'): del params[key]
                params.update(generator='categorymembers',gcmtitle='Category:'+q,gcmtype='file',gcmlimit=50)
            try:
                r=session.get(API,params=params,timeout=12)
                if r.status_code==429:
                    print("Rate limited, resume later")
                    return
                r.raise_for_status()
                body=r.json()
            except requests.RequestException as exc:
                print(dest,type(exc).__name__,flush=True)
                continue
            if 'error' in body:
                print(dest,body['error']['code'],flush=True)
                time.sleep(5)
                continue
            pages=body.get('query',{}).get('pages',{})
            leads=[]
            for p in pages.values():
                if p['title'] in old: continue
                ii=(p.get('imageinfo') or [{}])[0]
                if ii.get('mime')!='image/jpeg' or min(ii['width'],ii['height'])<224: continue
                meta={x['name']:str(x.get('value','')) for x in ii.get('metadata',[])}
                device=(meta.get('Make','')+' '+meta.get('Model','')).strip()
                if not PHONE_RE.search(device) or 'ipad' in device.lower(): continue
                ext=ii.get('extmetadata',{})
                def field(k):return strip_html(ext.get(k,{}).get('value',''))
                lic=field('LicenseShortName')
                if not OPEN_LIC_RE.search(lic) or BAD_LIC_RE.search(lic) or not field('Artist'):continue
                leads.append(dict(title=p['title'],page=ii['descriptionurl'],url=ii['url'],sha1=ii['sha1'],
                                  device=device,artist=field('Artist')[:200],description=field('ImageDescription')[:300],
                                  license=lic,terms=field('LicenseUrl'),size=ii['size'],label_hint=label))
            print(dest,len(pages),len(leads),flush=True)
            dest.write_text(json.dumps(leads,indent=2),encoding='utf8')
            time.sleep(1)
if __name__=='__main__': main()
