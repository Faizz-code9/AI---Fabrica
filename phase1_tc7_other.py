"""Extract deduplicated base images from TC7 train/ non-Denim classes for visual screening.
TC7 is already on disk at phase1/textileclass/source.zip (CC BY 4.0, Rahman et al.).
Never touches valid/ or test/ (publisher reserve).
"""
import csv
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

OUT = Path("phase1/tc7_other")
OUT.mkdir(parents=True, exist_ok=True)
SHEETS = Path("phase1/tc7_other_sheets")
SHEETS.mkdir(parents=True, exist_ok=True)

outer = zipfile.ZipFile("phase1/textileclass/source.zip")
inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
z = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))

# Group by Roboflow base filename (before _jpg.rf.) so we pick 1 unaugmented view per source photo.
def base_key(member: str) -> str:
    name = Path(member).name
    return re.split(r"_jpg\.rf\.|_jpeg\.rf\.|_png\.rf\.", name, maxsplit=1)[0]

CLASSES = ["Cotton", "Cotton MIxed", "Wool", "Polyester", "Viscose", "Silk"]
# Sample evenly up to 36 unique base photos per class for fast visual review & balanced negatives.
MAX_PER_CLS = {"Cotton": 40, "Cotton MIxed": 35, "Wool": 40, "Polyester": 35, "Viscose": 35, "Silk": 20}

rows = []
for cls in CLASSES:
    prefix = f"train/{cls}/"
    by_base = defaultdict(list)
    for n in sorted(z.namelist()):
        if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png")):
            by_base[base_key(n)].append(n)
    # Deterministic spread across all unique bases
    keys = sorted(by_base.keys())
    limit = MAX_PER_CLS[cls]
    if len(keys) > limit:
        step = len(keys) / limit
        chosen_keys = [keys[int(i * step)] for i in range(limit)]
    else:
        chosen_keys = keys
    saved = 0
    cls_slug = cls.replace(" ", "")
    cls_rows = []
    for k in chosen_keys:
        member = by_base[k][0]
        fname = f"{cls_slug}_{saved:03d}.jpg"
        data = z.read(member)
        (OUT / fname).write_bytes(data)
        rec = [fname, cls, member, k]
        rows.append(rec)
        cls_rows.append(rec)
        saved += 1
    print(f"{cls:14}: unique_bases={len(keys):3} -> extracted={saved:3}")

    # Render contact sheet(s) for this class
    COLS, ROWS, TW, TH, LH = 5, 5, 200, 200, 22
    for start in range(0, len(cls_rows), COLS * ROWS):
        chunk = cls_rows[start:start + COLS * ROWS]
        sheet = Image.new("RGB", (COLS * TW, ROWS * (TH + LH)), (248, 246, 240))
        draw = ImageDraw.Draw(sheet)
        for idx, rec in enumerate(chunk):
            c, rr = idx % COLS, idx // COLS
            x0, y0 = c * TW, rr * (TH + LH)
            with Image.open(OUT / rec[0]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((TW - 4, TH - 4))
                sheet.paste(im, (x0 + (TW - im.width) // 2, y0 + (TH - im.height) // 2))
            draw.rectangle([x0 + 2, y0 + TH, x0 + TW - 2, y0 + TH + LH - 2], fill=(45, 70, 60))
            draw.text((x0 + 6, y0 + TH + 4), rec[0].replace(".jpg", ""), fill=(255, 255, 255))
        sp = SHEETS / f"{cls_slug}_{start // (COLS * ROWS)}.jpg"
        sheet.save(sp, quality=85)

with (OUT / "sources.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["file", "tc7_class", "member", "base_key"])
    w.writerows(rows)
print(f"Total extracted: {len(rows)} -> {OUT}")
