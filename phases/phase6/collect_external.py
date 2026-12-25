"""Fetch a fixed evaluation-only sample from two public Kaggle archives."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import struct
from pathlib import Path
import zipfile
import zlib

import requests
from PIL import Image

DEST = Path(__file__).resolve().parents[2]/".runtime/phase64/external"
SOURCES = [
    ("rmshashi/fabric-defect-dataset", 223794424, {"hole":"Data Set/captured/Hole/"}),
    ("priemshpathirana/fabric-stain-dataset", 435572982,
     {"stain":"images/stain/", "clean":"images/defect_free/"})
]


def get_range(url, start, end, size):
    for _ in range(3):
        with requests.get(url, headers={"Range":f"bytes={start}-{end}"}, stream=True, timeout=60) as r:
            if r.status_code == 206 and r.headers.get("Content-Range")==f"bytes {start}-{end}/{size}":
                return r.content
    raise RuntimeError(f"Unexpected archive range or version for {url}")


def collect(slug, size, folders, *, dest=DEST, skip=0):
    url="https://www.kaggle.com/api/v1/datasets/download/"+slug
    cache=DEST/(slug.split("/")[0]+".tail")
    if not cache.exists():
        cache.write_bytes(get_range(url,size-1500000,size-1,size))
    tail=cache.read_bytes()
    archive=zipfile.ZipFile(io.BytesIO(tail))
    jobs=[]
    for label, prefix in folders.items():
        members=[m for m in archive.infolist() if m.filename.startswith(prefix) and m.filename.lower().endswith(".jpg")]
        assert len(members)>=24
        for part in range(4):
            start=part*len(members)//4+skip
            if start+6>(part+1)*len(members)//4:
                raise ValueError("Not enough images in this archive quarter")
            jobs.append((label,part,members[start:start+6]))

    def download(job):
        label,part,items=job
        offset=size-len(tail)
        start=items[0].header_offset+offset
        end=items[-1].header_offset+offset+items[-1].compress_size+1024
        paths=[dest/f"{label}_{part*6+i:02d}.jpg" for i in range(len(items))]
        if not all(p.exists() and zlib.crc32(p.read_bytes())==m.CRC for p,m in zip(paths,items)):
            block=get_range(url,start,end,size)
            # Decode the selected ZIP members and verify their original CRCs.
            for m,p in zip(items,paths):
                at=m.header_offset+offset-start
                assert block[at:at+4]==b"PK\x03\x04" and m.compress_type==zipfile.ZIP_DEFLATED
                name_length,extra_length=struct.unpack_from("<HH",block,at+26)
                begin=at+30+name_length+extra_length
                raw=zlib.decompress(block[begin:begin+m.compress_size],-15)
                assert len(raw)==m.file_size and zlib.crc32(raw)==m.CRC
                p.write_bytes(raw)
        rows=[]
        for item,p in zip(items,paths):
            raw=p.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            rows.append((p.name,label,slug,item.filename,hashlib.sha256(raw).hexdigest()))
        return rows

    with ThreadPoolExecutor(3) as pool:
        return [row for group in pool.map(download,jobs) for row in group]


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[]
    for source in SOURCES:
        rows.extend(collect(*source))
        print(len(rows),"photos verified")
    unique={}
    for row in rows:
        first=unique.setdefault(row[-1],row)
        if first[1]!=row[1]:
            raise ValueError("Conflicting labels on duplicate images")
    rows=list(unique.values())
    assert len(rows)==71
    with (DEST/"manifest.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["file","label","source","member","sha256"])
        writer.writerows(rows)
