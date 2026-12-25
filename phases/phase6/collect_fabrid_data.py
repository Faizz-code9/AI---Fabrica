"""Phase 6.2 (v2): Download & convert FabriD v5 (DOI 10.17632/vncdwps24r.5, CC BY 4.0)
real-world fabric defect dataset (3,166 unaugmented 640x640 images across 4 defect classes:
needle mark, hole, missing yarn, stain + defect-free empty labels) into YOLO bbox format.
Converts polygon segmentation labels to tight axis-aligned bounding boxes [cls, cx, cy, w, h].
Also appends clean Phase 1 v4 fabric negatives (train=60, val=20) so clean studio swatches
never trigger false boxes.
"""
import csv
import io
import random
import re
import struct
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phases" / "phase6" / "fabrid_data"
ARCHIVE = "https://data.mendeley.com/public-api/zip/vncdwps24r/download/5"
TOTAL_SIZE = 884587288
TAIL_SIZE = 4 * 1024 * 1024
SEED = 606

SRC_SPLIT = {"train": "train", "val": "valid", "test": "test"}
CLASS_NAMES = ["needle mark", "hole", "missing yarn", "stain"]


def range_get(start: int, end: int) -> bytes:
    for attempt in range(4):
        try:
            with requests.get(ARCHIVE, headers={"Range": f"bytes={start}-{end}"}, timeout=45) as r:
                if r.status_code == 206:
                    return r.content
        except Exception:
            if attempt == 3:
                raise
    raise RuntimeError(f"Range fetch failed {start}-{end}")


def read_member(info: zipfile.ZipInfo) -> bytes:
    start = info.header_offset
    # Bound end to avoid requesting past EOF
    end = min(TOTAL_SIZE - 1, start + info.compress_size + 2048)
    raw = range_get(start, end)
    fn_len, ex_len = struct.unpack_from("<HH", raw, 26)
    pos = 30 + fn_len + ex_len
    comp = raw[pos:pos + info.compress_size]
    data = zlib.decompress(comp, -15) if info.compress_type == 8 else comp
    if (zlib.crc32(data) & 0xFFFFFFFF) != (info.CRC & 0xFFFFFFFF):
        raise ValueError(f"CRC mismatch {info.filename}")
    return data


def base_stem(name: str) -> str:
    return re.split(r"_jpg\.rf\.|_JPG\.rf\.|_jpeg\.rf\.|_png\.rf\.", Path(name).name, maxsplit=1)[0]


def poly_to_bbox_txt(raw_txt: str) -> tuple[str, list[int]]:
    """Convert YOLO polygon or bbox lines into clean axis-aligned YOLO bbox lines."""
    lines = []
    cls_ids = []
    for line in raw_txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        coords = list(map(float, parts[1:]))
        if len(coords) == 4:
            cx, cy, w, h = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = coords[0::2]
            ys = coords[1::2]
            x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
            y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w / 2.0, y1 + h / 2.0
        else:
            continue
        if w <= 0.004 or h <= 0.004:
            continue
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        w = min(w, 1.0)
        h = min(h, 1.0)
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        cls_ids.append(cls_id)
    return ("\n".join(lines) + "\n" if lines else ""), cls_ids


def main():
    for sp in SRC_SPLIT:
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)

    print("Reading FabriD zip central directory...", flush=True)
    tail_start = TOTAL_SIZE - TAIL_SIZE
    tail = range_get(tail_start, TOTAL_SIZE - 1)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    assert eocd_pos != -1, "EOCD not found"
    cd_size, cd_off = struct.unpack_from("<II", tail, eocd_pos + 12)
    cd_bytes = tail[cd_off - tail_start:cd_off - tail_start + cd_size] if cd_off >= tail_start else range_get(cd_off, cd_off + cd_size - 1)
    eocd = tail[eocd_pos:eocd_pos + 22]
    z = zipfile.ZipFile(io.BytesIO(cd_bytes + eocd[:16] + struct.pack("<I", 0) + eocd[20:]))

    split_bases = {}
    totals = {}
    cls_counts = Counter()
    empty_counts = Counter()

    for dst_sp, src_sp in SRC_SPLIT.items():
        imgs = {}
        lbls = {}
        for info in z.filelist:
            fn = info.filename
            if "yolov11(annotation dataset)" not in fn:
                continue
            if f"/{src_sp}/images/" in fn and fn.lower().endswith(".jpg"):
                imgs[Path(fn).stem] = info
            elif f"/{src_sp}/labels/" in fn and fn.lower().endswith(".txt"):
                lbls[Path(fn).stem] = info
        stems = sorted(imgs.keys() & lbls.keys())
        split_bases[dst_sp] = {base_stem(s) for s in stems}
        print(f"{dst_sp:5}: downloading {len(stems)} pairs...", flush=True)

        def fetch_one(st):
            try:
                img_b = read_member(imgs[st])
                lbl_b = read_member(lbls[st]).decode("utf-8", errors="ignore")
                return st, img_b, lbl_b, None
            except Exception as exc:
                return st, None, None, exc

        # Resume support: preserve existing downloaded files matching *_<base_stem>.jpg
        existing_by_base = {}
        for p in (OUT / "images" / dst_sp).glob("*.jpg"):
            if p.name.startswith("cleanbg_") or p.stat().st_size == 0:
                continue
            parts = p.stem.split("_", 1)
            if len(parts) == 2 and parts[0].isdigit():
                lp = OUT / "labels" / dst_sp / f"{p.stem}.txt"
                if lp.exists():
                    existing_by_base[parts[1]] = (p, lp)
        next_idx = 0
        for p, lp in existing_by_base.values():
            idx = int(p.stem.split("_", 1)[0])
            if idx >= next_idx:
                next_idx = idx + 1
            txt = lp.read_text(encoding="utf-8", errors="ignore").strip()
            if not txt:
                empty_counts[dst_sp] += 1
            else:
                for ln in txt.splitlines():
                    ps = ln.split()
                    if ps:
                        cls_counts[(dst_sp, int(ps[0]))] += 1
        todo = [st for st in stems if base_stem(st) not in existing_by_base]
        saved = len(existing_by_base)
        if saved:
            print(f"  resuming: {saved} already saved, {len(todo)} remaining", flush=True)
        failed = 0
        with ThreadPoolExecutor(10) as pool:
            for st, img_b, lbl_b, err in pool.map(fetch_one, todo):
                if err is not None:
                    failed += 1
                    if failed <= 5:
                        print(f"  WARN {st}: {err}", flush=True)
                    continue
                try:
                    bbox_txt, cids = poly_to_bbox_txt(lbl_b)
                    out_stem = f"{next_idx:04d}_{base_stem(st)}"
                    next_idx += 1
                    (OUT / "images" / dst_sp / f"{out_stem}.jpg").write_bytes(img_b)
                    (OUT / "labels" / dst_sp / f"{out_stem}.txt").write_text(bbox_txt, encoding="utf-8")
                    if not cids:
                        empty_counts[dst_sp] += 1
                    for c in cids:
                        cls_counts[(dst_sp, c)] += 1
                    saved += 1
                except Exception as exc:
                    failed += 1
                    if failed <= 5:
                        print(f"  WARN {st}: {exc}", flush=True)
        totals[dst_sp] = saved
        print(f"  saved={saved}, failed={failed}, defect_free={empty_counts[dst_sp]}", flush=True)

    # Check cross-split base-name overlap
    print("\nCross-split base stem overlap:",
          "train∩val=", len(split_bases["train"] & split_bases["val"]),
          "train∩test=", len(split_bases["train"] & split_bases["test"]),
          "val∩test=", len(split_bases["val"] & split_bases["test"]))

    # Print box counts per split/class
    print("\nBounding-box instance counts:")
    for dst_sp in SRC_SPLIT:
        row = {CLASS_NAMES[c]: cls_counts[(dst_sp, c)] for c in range(len(CLASS_NAMES))}
        print(f"  {dst_sp:5}: {row} | empty={empty_counts[dst_sp]}")

    # Append clean Phase 1 v4 fabric negatives (zero false alarms on studio swatches)
    rng = random.Random(SEED)
    tr_v4 = list(csv.DictReader((ROOT / "phases/phase1/train.csv").open(encoding="utf-8-sig")))
    va_v4 = list(csv.DictReader((ROOT / "phases/phase1/validation.csv").open(encoding="utf-8-sig")))
    rng.shuffle(tr_v4)
    rng.shuffle(va_v4)
    neg_counts = {}
    for dst_sp, pool_rows, lim in [("train", tr_v4, 60), ("val", va_v4, 20)]:
        n_added = 0
        for r in pool_rows:
            if n_added >= lim:
                break
            src_p = ROOT / r["path"]
            if not src_p.exists():
                for base in (ROOT / "phases", ROOT / "datasets"):
                    if (base / r["path"]).exists():
                        src_p = base / r["path"]
                        break
            if not src_p.exists():
                continue
            try:
                with Image.open(src_p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb.thumbnail((640, 640))
                    rgb.save(OUT / "images" / dst_sp / f"cleanbg_{n_added:03d}.jpg", quality=90)
                (OUT / "labels" / dst_sp / f"cleanbg_{n_added:03d}.txt").write_text("", encoding="utf-8")
                n_added += 1
            except Exception:
                continue
        neg_counts[dst_sp] = n_added
    print(f"Added Phase 1 v4 clean negatives: {neg_counts}")

    # Write data.yaml
    yaml_text = (
        f"path: {OUT.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        + "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
        + "\n"
    )
    (OUT / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # Save visual GT contact sheet (4x4: 4 examples per class from train/)
    colors = [(255, 190, 0), (255, 50, 50), (0, 200, 255), (255, 100, 0)]
    picks = []
    lbl_files = sorted(p for p in (OUT / "labels" / "train").glob("*.txt") if not p.name.startswith("cleanbg_"))
    for c in range(len(CLASS_NAMES)):
        matched = []
        for lp in lbl_files:
            txt = lp.read_text().strip()
            if any(ln.startswith(f"{c} ") for ln in txt.splitlines()):
                matched.append(lp)
            if len(matched) >= 4:
                break
        picks.extend(matched)
    tw, th = 320, 320
    sheet = Image.new("RGB", (4 * tw, 4 * th), (25, 25, 25))
    for i, lp in enumerate(picks[:16]):
        ip = OUT / "images" / "train" / f"{lp.stem}.jpg"
        im = Image.open(ip).convert("RGB").resize((tw, th))
        draw = ImageDraw.Draw(im)
        for ln in lp.read_text().splitlines():
            ps = ln.split()
            if len(ps) == 5:
                cid = int(ps[0])
                _, cx, cy, w, h = map(float, ps)
                x1, y1 = (cx - w / 2) * tw, (cy - h / 2) * th
                x2, y2 = (cx + w / 2) * tw, (cy + h / 2) * th
                draw.rectangle([x1, y1, x2, y2], outline=colors[cid], width=3)
                draw.text((max(2, x1 + 2), max(2, y1 - 12)), CLASS_NAMES[cid], fill=colors[cid])
        sheet.paste(im, ((i % 4) * tw, (i // 4) * th))
    gt_path = ROOT / "phases" / "phase6" / "fabrid_gt_check.jpg"
    sheet.save(gt_path, quality=88)
    print(f"Wrote {OUT / 'data.yaml'} and {gt_path}")


if __name__ == "__main__":
    main()
