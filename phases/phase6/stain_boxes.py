"""Score source-provided stain boxes separately from image-level folder labels."""
import csv
import json
import struct
import zipfile
import zlib

from PIL import Image
from collect_external import DEST, SOURCES, get_range
from compare_sessions import predict, checkpoint, digest
from evaluate_detector import score, BASE, HERE


def read_labels(dest=DEST):
    slug,size,_=SOURCES[1]
    cache=DEST/"annotations.bin"
    if not cache.exists():
        cache.write_bytes(get_range("https://www.kaggle.com/api/v1/datasets/download/"+slug,
                                    0,57714,size))
    block=cache.read_bytes()
    with (dest/"manifest.csv").open() as f:
        items=[r for r in csv.DictReader(f) if r["source"]==slug]
    assert len(items)==48
    with zipfile.ZipFile(DEST/"priemshpathirana.tail") as archive:
        for row in items:
            member=row["member"].replace("images/","annotations/").replace(".jpg",".txt")
            m=archive.getinfo(member)
            at=m.header_offset+size-1500000
            assert block[at:at+4]==b"PK\x03\x04"
            begin=at+30+sum(struct.unpack_from("<HH",block,at+26))
            raw=block[begin:begin+m.compress_size]
            if m.compress_type==zipfile.ZIP_DEFLATED:
                raw=zlib.decompress(raw,-15)
            assert zlib.crc32(raw)==m.CRC
            truth=[]
            for line in raw.decode().splitlines():
                if line.strip():
                    k,x,y,w,h=map(float,line.split())
                    assert k==0 and all(0<=t<=1 for t in (x,y,w,h))
                    truth.append([3,x,y,w,h])
            assert bool(truth)==(row["label"]=="stain")
            p=dest/row["file"]
            assert digest(p)==row["sha256"]
            with Image.open(p) as im:
                assert im.getexif().get(274,1)==1
                yield im.size,p,truth


def main():
    data=list(read_labels())
    results={}
    for name,pt,mapping in (("pilot",checkpoint("pilot"),{0:1,1:3}),
                            ("focused",checkpoint("focused"),{0:1,1:3}),
                            ("incumbent",HERE/"fabrid_yolo_best.pt",{1:1,3:3})):
        rows=[]
        for size in sorted({s for s,_,_ in data}):
            group=[(p,t) for s,p,t in data if s==size]
            predictions=predict(pt,mapping,[p for p,_ in group])
            rows.extend(dict(truth=t,boxes=b) for (_,t),b in zip(group,predictions,strict=True))
        results[name]=dict(weights=digest(pt),stain=score(rows,BASE)["stain"])
    print(results)
    (HERE/"stain_box_results.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
