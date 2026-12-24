"""Build numbered JPEG contact sheets for fast visual screening of Wikimedia candidates."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path("phase1/wikimedia")
OUT = Path("phase1/wm_sheets")
OUT.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader((ROOT / "credits.csv").open(encoding="utf-8-sig")))
by_label = {}
for r in rows:
    by_label.setdefault(r["label"], []).append(r)

COLS, ROWS = 5, 5
PER_SHEET = COLS * ROWS
TW, TH = 220, 220
LABEL_H = 26

for label, items in sorted(by_label.items()):
    for start in range(0, len(items), PER_SHEET):
        chunk = items[start:start + PER_SHEET]
        sheet = Image.new("RGB", (COLS * TW, ROWS * (TH + LABEL_H)), (248, 246, 240))
        draw = ImageDraw.Draw(sheet)
        for idx, r in enumerate(chunk):
            c = idx % COLS
            rr = idx // COLS
            x0, y0 = c * TW, rr * (TH + LABEL_H)
            p = ROOT / r["file"]
            try:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((TW - 6, TH - 6))
                    px = x0 + (TW - im.width) // 2
                    py = y0 + (TH - im.height) // 2
                    sheet.paste(im, (px, py))
            except Exception:
                draw.rectangle([x0 + 4, y0 + 4, x0 + TW - 4, y0 + TH - 4], fill=(220, 180, 180))
            tag = "P" if r["capture"] == "phone" else ("C" if r["capture"] == "camera" else "?")
            num = r["file"].split("_")[1].split(".")[0]
            bg = (22, 80, 56) if tag == "P" else ((55, 75, 110) if tag == "C" else (110, 100, 90))
            draw.rectangle([x0 + 2, y0 + TH, x0 + TW - 2, y0 + TH + LABEL_H - 2], fill=bg)
            draw.text((x0 + 8, y0 + TH + 5), f"{num} [{tag}] {r['category'][:20]}", fill=(255, 255, 255))
        out_path = OUT / f"{label}_{start // PER_SHEET}.jpg"
        sheet.save(out_path, quality=88)
        print(f"wrote {out_path} ({len(chunk)} items)")
