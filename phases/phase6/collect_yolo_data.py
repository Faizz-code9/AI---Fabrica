"""Phase 6.2: Build clean, deduplicated full-frame YOLOv8 dataset from Mendeley FabricSpotDefect v1
(CC BY 4.0) via HTTP byte-range requests, picking the cleanest (lowest salt-and-pepper noise)
view per base image in train/ and adding clean background negatives from Phase 1 v4 train/
(empty .txt labels) so YOLOv8n avoids false boxes on spotless fabrics.
"""
import csv
import io
import random
import re
import struct
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phases" / "phase6" / "yolo_data"
ARCHIVE = "https://data.mendeley.com/public-api/zip/6574nhzm8x/download/1"
CD_OFFSET = 939581889
CD_END = 941581888
SEED = 606

TARGETS = {"train": 240, "val": 70, "test": 70}
SRC_SPLIT = {"train": "train", "val": "valid", "test": "test"}


def range_get(start: int, end: int) -> bytes:
    for attempt in range(3):
        try:
            with requests.get(ARCHIVE, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=45) as r:
                if r.status_code == 206:
                    return r.content
        except Exception:
            if attempt == 2:
                raise
    raise RuntimeError(f"Range fetch failed {start}-{end}")


def read_member(info: zipfile.ZipInfo) -> bytes:
    start = info.header_offset + CD_OFFSET
    raw = range_get(start, start + info.compress_size + 1023)
    fn_len, ex_len = struct.unpack_from("<HH", raw, 26)
    pos = 30 + fn_len + ex_len
    comp = raw[pos:pos + info.compress_size]
    data = zlib.decompress(comp, -15) if info.compress_type == 8 else comp
    if (zlib.crc32(data) & 0xFFFFFFFF) != (info.CRC & 0xFFFFFFFF):
        raise ValueError(f"CRC mismatch {info.filename}")
    return data


def base_id(name: str) -> str:
    return re.split(r"_jpg\.rf\.|_jpeg\.rf\.|_png\.rf\.", Path(name).name, maxsplit=1)[0]


def sp_noise_score(img_bytes: bytes) -> float:
    with Image.open(io.BytesIO(img_bytes)) as im:
        g_im = im.convert("L").resize((160, 160))
    g = np.asarray(g_im, dtype=np.float32)
    med = np.asarray(g_im.filter(ImageFilter.MedianFilter(3)), dtype=np.float32)
    return float(np.mean(np.abs(g - med) > 55.0))


def normalize_yolo_txt(raw_txt: str) -> str:
    # Single class: 0 = spot
    lines = []
    for line in raw_txt.splitlines():
        p = line.strip().split()
        if len(p) >= 5:
            lines.append("0 " + " ".join(p[1:5]))
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    for sp in TARGETS:
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

    print("Reading FabricSpotDefect zip central directory...", flush=True)
    z = zipfile.ZipFile(io.BytesIO(range_get(CD_OFFSET, CD_END)))

    # Inspect dataset data.yaml if present
    for info in z.filelist:
        if info.filename.endswith("data.yaml"):
            try:
                print("Upstream data.yaml:\n" + read_member(info).decode("utf-8", errors="ignore").strip(), flush=True)
            except Exception:
                pass
            break

    rng = random.Random(SEED)
    class_seen = Counter()
    totals = {}

    for dst_sp, src_sp in SRC_SPLIT.items():
        img_groups = defaultdict(dict)  # base_id -> {stem: info}
        lbl_groups = defaultdict(dict)
        for info in z.filelist:
            fn = info.filename
            if f"/Augmented/YOLOv8/{src_sp}/images/" in fn and fn.lower().endswith(".jpg"):
                img_groups[base_id(fn)][Path(fn).stem] = info
            elif f"/Augmented/YOLOv8/{src_sp}/labels/" in fn and fn.lower().endswith(".txt"):
                lbl_groups[base_id(fn)][Path(fn).stem] = info
        common = sorted(img_groups.keys() & lbl_groups.keys())
        rng.shuffle(common)
        chosen = common[:min(len(common), TARGETS[dst_sp])]
        print(f"{dst_sp:5}: unique={len(common):3} -> fetching {len(chosen):3}...", flush=True)

        def fetch_best(bid):
            stems = sorted(img_groups[bid].keys() & lbl_groups[bid].keys())
            best = None
            for st in stems:
                try:
                    raw_img = read_member(img_groups[bid][st])
                    raw_lbl = read_member(lbl_groups[bid][st]).decode("utf-8", errors="ignore")
                    ns = sp_noise_score(raw_img)
                    if best is None or ns < best[0]:
                        best = (ns, raw_img, raw_lbl)
                    if ns < 0.002:
                        break  # Already super clean!
                except Exception:
                    continue
            return bid, best

        saved = 0
        noisy_skipped = 0
        with ThreadPoolExecutor(6) as pool:
            for bid, best in pool.map(fetch_best, chosen):
                if best is None:
                    continue
                ns, raw_img, raw_lbl = best
                if ns > 0.025 and dst_sp == "train":
                    noisy_skipped += 1
                    continue
                for line in raw_lbl.splitlines():
                    ps = line.strip().split()
                    if ps:
                        class_seen[ps[0]] += 1
                (OUT / "images" / dst_sp / f"{bid}.jpg").write_bytes(raw_img)
                (OUT / "labels" / dst_sp / f"{bid}.txt").write_text(normalize_yolo_txt(raw_lbl), encoding="utf-8")
                saved += 1
        totals[dst_sp] = saved
        print(f"  saved={saved} (noisy_skipped={noisy_skipped})", flush=True)

    # Add verified clean fabric background negatives (empty label .txt) from Phase 1 v4 train/ & val/
    # ONLY clean non-defect fabrics so YOLOv8n avoids drawing false boxes on clean swatches!
    tr_v4 = list(csv.DictReader((ROOT / "phases/phase1/train.csv").open(encoding="utf-8-sig")))
    va_v4 = list(csv.DictReader((ROOT / "phases/phase1/validation.csv").open(encoding="utf-8-sig")))
    rng.shuffle(tr_v4)
    rng.shuffle(va_v4)
    neg_counts = {}
    for dst_sp, pool_rows, lim in [("train", tr_v4, 40), ("val", va_v4, 15)]:
        n_added = 0
        for r in pool_rows:
            if n_added >= lim:
                break
            src_p = ROOT / r["path"]
            if not src_p.exists():
                continue
            try:
                with Image.open(src_p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb.thumbnail((640, 640))
                    dst_name = f"cleanbg_{n_added:03d}.jpg"
                    rgb.save(OUT / "images" / dst_sp / dst_name, quality=90)
                (OUT / "labels" / dst_sp / f"cleanbg_{n_added:03d}.txt").write_text("", encoding="utf-8")
                n_added += 1
            except Exception:
                continue
        neg_counts[dst_sp] = n_added
    print(f"Added clean background negatives: {neg_counts}", flush=True)
    print(f"Upstream box class IDs seen: {dict(class_seen)} -> mapped to single class 0='spot'", flush=True)

    yaml_text = (
        f"path: {OUT.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: spot\n"
    )
    (OUT / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Wrote {OUT / 'data.yaml'} | totals={totals} + negs={neg_counts}")


if __name__ == "__main__":
    main()
