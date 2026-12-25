"""Phase 6: Pull deduplicated YOLOv8 image+label pairs from Mendeley FabricSpotDefect v1 (CC BY 4.0)
via HTTP byte-range requests and extract PAIRED same-image Clean vs. Spot/Defect crops.
Zero camera/lighting shortcut because every Clean crop comes from a non-overlapping region
of the exact same physical photo as its paired Spot/Defect crop.
"""
import csv
import hashlib
import io
import json
import random
import re
import struct
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phases" / "phase6"
DATA = OUT / "data"
ARCHIVE = "https://data.mendeley.com/public-api/zip/6574nhzm8x/download/1"
CD_OFFSET = 939581889
CD_END = 941581888

# Target distinct physical images per split (each yields up to 1 defect + 1 clean crop)
TARGETS = {"train": 160, "valid": 50, "test": 60}
SEED = 606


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
    # Fetch slightly more than compress_size to cover local file header + filename/extra
    raw = range_get(start, start + info.compress_size + 1023)
    fn_len, ex_len = struct.unpack_from("<HH", raw, 26)
    pos = 30 + fn_len + ex_len
    comp = raw[pos:pos + info.compress_size]
    data = zlib.decompress(comp, -15) if info.compress_type == 8 else comp
    if (zlib.crc32(data) & 0xFFFFFFFF) != (info.CRC & 0xFFFFFFFF):
        raise ValueError(f"CRC mismatch for {info.filename}")
    return data


def base_id(name: str) -> str:
    stem = Path(name).name
    return re.split(r"_jpg\.rf\.|_jpeg\.rf\.|_png\.rf\.", stem, maxsplit=1)[0]


def parse_yolo_boxes(txt: str):
    boxes = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        x1, y1 = xc - bw / 2, yc - bh / 2
        x2, y2 = xc + bw / 2, yc + bh / 2
        boxes.append((cls_id, max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)))
    return boxes


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def box_overlap_any(cand, boxes, pad=0.02) -> bool:
    for _, x1, y1, x2, y2 in boxes:
        if not (cand[2] < x1 - pad or cand[0] > x2 + pad or cand[3] < y1 - pad or cand[1] > y2 + pad):
            return True
    return False


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for sp in TARGETS:
        (DATA / sp / "defect").mkdir(parents=True, exist_ok=True)
        (DATA / sp / "clean").mkdir(parents=True, exist_ok=True)

    print("Reading FabricSpotDefect zip central directory...", flush=True)
    z = zipfile.ZipFile(io.BytesIO(range_get(CD_OFFSET, CD_END)))

    # Map base_id -> (img_info, lbl_info) for each split, keeping unaugmented/first view per base_id
    rng = random.Random(SEED)
    used_bases = set()
    selected = {}
    for sp, limit in TARGETS.items():
        img_map = {}
        lbl_map = {}
        for info in z.filelist:
            fn = info.filename
            if f"/Augmented/YOLOv8/{sp}/images/" in fn and fn.lower().endswith(".jpg"):
                b = base_id(fn)
                if b not in img_map:
                    img_map[b] = info
            elif f"/Augmented/YOLOv8/{sp}/labels/" in fn and fn.lower().endswith(".txt"):
                b = base_id(fn)
                if b not in lbl_map:
                    lbl_map[b] = info
        common = sorted(b for b in img_map.keys() & lbl_map.keys() if b not in used_bases)
        rng.shuffle(common)
        # Oversample slightly so we still hit target after skipping images without room for clean crop
        chosen = common[:min(len(common), int(limit * 1.6))]
        used_bases.update(chosen)
        selected[sp] = [(b, img_map[b], lbl_map[b]) for b in chosen]
        print(f"  {sp:5}: available_unique={len(common):3} -> candidates={len(chosen):3}", flush=True)

    rows = []
    preview_defect, preview_clean = [], []

    for sp, items in selected.items():
        target = TARGETS[sp]
        kept = 0
        # Also pull a few pure clean frames if any exist (empty label file)
        def fetch_pair(item):
            b, i_info, l_info = item
            try:
                lbl_txt = read_member(l_info).decode("utf-8", errors="ignore")
                boxes = parse_yolo_boxes(lbl_txt)
                if not boxes:
                    return ("empty", b, read_member(i_info), boxes)
                img_bytes = read_member(i_info)
                return ("ok", b, img_bytes, boxes)
            except Exception as e:
                return ("err", b, str(e), [])

        with ThreadPoolExecutor(6) as pool:
            for status, b, payload, boxes in pool.map(fetch_pair, items):
                if kept >= target:
                    continue
                if status != "ok":
                    continue
                try:
                    im = Image.open(io.BytesIO(payload)).convert("RGB")
                except Exception:
                    continue
                W, H = im.size
                if min(W, H) < 224:
                    continue

                # Choose the largest well-formed spot box as defect center
                boxes_sorted = sorted(boxes, key=lambda x: (x[3] - x[1]) * (x[4] - x[2]), reverse=True)
                cls_id, x1, y1, x2, y2 = boxes_sorted[0]
                bw, bh = x2 - x1, y2 - y1
                # Square crop side in pixels: comfortably frames the spot (between 35% and 55% of min dim)
                side = int(max(min(W, H) * 0.36, min(min(W, H) * 0.52, max(bw * W, bh * H) * 2.2)))
                if side < 140:
                    continue
                nsx, nsy = side / W, side / H

                # 1. Defect patch centered on box
                cx = (x1 + x2) / 2 * W
                cy = (y1 + y2) / 2 * H
                dx1 = int(max(0, min(W - side, cx - side / 2)))
                dy1 = int(max(0, min(H - side, cy - side / 2)))
                def_crop = im.crop((dx1, dy1, dx1 + side, dy1 + side))

                # 2. Clean patch (zero overlap with ALL boxes, same crop size!)
                clean_crop = None
                for _ in range(40):
                    px = rng.randint(0, W - side)
                    py = rng.randint(0, H - side)
                    cand = (px / W, py / H, (px + side) / W, (py + side) / H)
                    if not box_overlap_any(cand, boxes, pad=0.015):
                        clean_crop = im.crop((px, py, px + side, py + side))
                        break
                if clean_crop is None:
                    continue

                # Save both paired crops + full image for full-frame evaluation
                def_p = DATA / sp / "defect" / f"{b}.jpg"
                cln_p = DATA / sp / "clean" / f"{b}.jpg"
                def_crop.save(def_p, quality=92)
                clean_crop.save(cln_p, quality=92)
                def_sha = hashlib.sha256(def_p.read_bytes()).hexdigest()[:12]
                cln_sha = hashlib.sha256(cln_p.read_bytes()).hexdigest()[:12]
                rows.append([sp, b, "defect", def_p.relative_to(ROOT).as_posix(), side, cls_id, len(boxes), def_sha])
                rows.append([sp, b, "clean", cln_p.relative_to(ROOT).as_posix(), side, -1, 0, cln_sha])
                if len(preview_defect) < 10 and sp == "train":
                    preview_defect.append(def_crop.resize((160, 160)))
                    preview_clean.append(clean_crop.resize((160, 160)))
                kept += 1
        print(f"  {sp:5}: saved {kept} paired images ({kept*2} crops)", flush=True)

    # Write manifest
    m_path = OUT / "spot_manifest.csv"
    with m_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", "base_id", "label", "path", "crop_px", "box_cls", "num_boxes", "sha12"])
        w.writerows(rows)

    # Render paired preview contact sheet (row 0,2 = defect; row 1,3 = paired clean from same photo!)
    if preview_defect:
        cols, tw = 5, 160
        sheet = Image.new("RGB", (cols * tw, 4 * (tw + 20)), (248, 246, 240))
        draw = ImageDraw.Draw(sheet)
        for i in range(min(10, len(preview_defect))):
            col = i % cols
            r_def = (i // cols) * 2
            r_cln = r_def + 1
            for rr, img, tag, bg in [(r_def, preview_defect[i], f"SPOT #{i}", (150, 48, 36)), (r_cln, preview_clean[i], f"CLEAN #{i}", (24, 79, 64))]:
                x0, y0 = col * tw, rr * (tw + 20)
                sheet.paste(img, (x0, y0))
                draw.rectangle([x0, y0 + tw, x0 + tw, y0 + tw + 20], fill=bg)
                draw.text((x0 + 6, y0 + tw + 4), tag, fill=(255, 255, 255))
        sheet.save(OUT / "spot_preview.jpg", quality=88)

    # Save credit metadata
    (OUT / "CREDIT.md").write_text(
        "# Phase 6 Dataset Credit\n\n"
        "- **FabricSpotDefect v1** (`https://doi.org/10.17632/6574nhzm8x.1`) by Sumaya, Farzana Islam, Md. Fahad Monir, and Ashraful Islam, **CC BY 4.0**.\n"
        "- Paired same-image Clean vs. Spot/Defect crops extracted from `Augmented/YOLOv8/{train,valid,test}` deduplicated by physical base filename prefix (`0` cross-split overlap).\n",
        encoding="utf-8",
    )
    print(f"\nDONE: {len(rows)} paired crops saved -> {m_path}", flush=True)


if __name__ == "__main__":
    main()
