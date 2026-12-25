"""Targeted Wikimedia Commons search for close-up Satin, Velvet, Denim, Lace & Other fabrics."""
import csv
import hashlib
import html
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2] / "phases/phase1/wikimedia_t2"
ROOT.mkdir(parents=True, exist_ok=True)
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "TextileLoopAIResearch/1.0 (https://github.com/textile-loop; educational prototype)"}

OPEN_LIC_RE = re.compile(r"^(cc0|public domain|pd-|cc by [0-9]|cc by-sa [0-9])", re.I)
BAD_LIC_RE = re.compile(r"\b(nc|nd|non-commercial|no deriv|fair use)\b", re.I)
BAD_TITLE_RE = re.compile(
    r"(logo|icon|diagram|map|chart|flag|stamp|coin|painting|engraving|drawing|sketch|illustration|"
    r"poster|concert|stage|band|singer|actor|actress|portrait|wedding|bride|shoe|heel|boot|hat|"
    r"couch|sofa|chair|curtain room|theatre|museum exterior|building|car\b|bus|dog|cat|teddy|"
    r"plush toy|jewelry box|ring box|eraser|brooch|medal|crown|throne|church|altar)",
    re.I,
)
PHONE_RE = re.compile(
    r"iphone|ipad|pixel|galaxy|\bsm-[a-z0-9]|\bgt-[a-z0-9]|redmi|xiaomi|pocophone|\bpoco\b|oneplus|"
    r"\boppo\b|\bvivo\b|realme|huawei|honor|motorola|\bmoto |nokia|xperia|lg-|htc |android|infinix|tecno|nothing phone",
    re.I,
)

# Pull already-downloaded sha1s from phase1/wikimedia so we never duplicate.
EXISTING_SHA256 = set()
old_credits = Path("phase1/wikimedia/credits.csv")
if old_credits.exists():
    for r in csv.DictReader(old_credits.open(encoding="utf-8-sig")):
        EXISTING_SHA256.add(r["sha256"])

SEARCHES = {
    "Denim": [
        "intitle:denim texture", "intitle:denim fabric", "intitle:denim closeup",
        "intitle:denim weave", "intitle:selvedge", "intitle:jeans fabric", "intitle:jeans texture",
    ],
    "Velvet": [
        "intitle:velvet fabric", "intitle:velvet texture", "intitle:crushed velvet",
        "intitle:red velvet fabric", "intitle:blue velvet fabric", "intitle:black velvet fabric",
        "intitle:velour fabric", "intitle:velvet cloth", "intitle:velvet closeup",
    ],
    "Satin": [
        "intitle:satin fabric", "intitle:satin texture", "intitle:silk satin",
        "intitle:charmeuse", "intitle:duchesse satin", "intitle:satin ribbon",
        "intitle:satin weave", "intitle:satin cloth", "intitle:polyester satin",
    ],
    "Other": [
        "intitle:corduroy fabric", "intitle:corduroy texture", "intitle:fleece fabric",
        "intitle:chiffon fabric", "intitle:terry cloth", "intitle:tweed fabric",
        "intitle:flannel fabric", "intitle:linen texture", "intitle:burlap texture",
        "intitle:wool texture", "intitle:cotton twill", "intitle:organza",
    ],
}

def strip_html(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()

def api_get(s, params):
    for attempt in range(3):
        try:
            r = s.get(API, params={**params, "format": "json"}, timeout=25)
            if r.status_code == 429:
                time.sleep(2 + attempt * 2)
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(1 + attempt)
    return {}

def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    rows = []
    seen_sha1 = set()

    for label, qs in SEARCHES.items():
        titles = {}
        for q in qs:
            d = api_get(s, {"action": "query", "list": "search", "srnamespace": 6, "srsearch": q, "srlimit": 35})
            for hit in d.get("query", {}).get("search", []):
                t = hit["title"]
                if t not in titles and not BAD_TITLE_RE.search(t):
                    titles[t] = q
        print(f"=== {label}: {len(titles)} search hits ===", flush=True)
        items = []
        tlist = list(titles.keys())
        for i in range(0, len(tlist), 25):
            d = api_get(s, {
                "action": "query", "titles": "|".join(tlist[i:i+25]), "prop": "imageinfo",
                "iiprop": "url|size|mime|sha1|extmetadata|metadata", "iiurlwidth": 800,
            })
            for p in d.get("query", {}).get("pages", {}).values():
                ii = (p.get("imageinfo") or [None])[0]
                if not ii or ii.get("mime") not in ("image/jpeg", "image/png"):
                    continue
                w, h = ii.get("width", 0), ii.get("height", 0)
                if min(w, h) < 224 or max(w, h) / max(1, min(w, h)) > 3.0:
                    continue
                ext = ii.get("extmetadata", {})
                lic = strip_html((ext.get("LicenseShortName") or {}).get("value", ""))
                if not lic or BAD_LIC_RE.search(lic) or not OPEN_LIC_RE.search(lic):
                    continue
                sha1 = ii.get("sha1", "")
                if sha1 in seen_sha1:
                    continue
                seen_sha1.add(sha1)
                meta = {m["name"]: str(m["value"]) for m in (ii.get("metadata") or []) if "name" in m and "value" in m}
                device = f"{strip_html(meta.get('Make',''))} {strip_html(meta.get('Model',''))}".strip() or "unknown"
                capture = "phone" if PHONE_RE.search(device) else ("camera" if device != "unknown" else "commons device unknown")
                use_thumb = ii.get("size", 0) > 1_800_000 and bool(ii.get("thumburl"))
                items.append({
                    "title": p["title"],
                    "query": titles[p["title"]],
                    "url": ii["thumburl"] if use_thumb else ii["url"],
                    "page_url": ii.get("descriptionurl", f"https://commons.wikimedia.org/wiki/{quote(p['title'].replace(' ', '_'))}"),
                    "is_thumb": use_thumb, "sha1": sha1, "mime": ii["mime"],
                    "license": lic, "license_url": strip_html((ext.get("LicenseUrl") or {}).get("value", "")),
                    "artist": (strip_html((ext.get("Artist") or {}).get("value", "")) or "unknown")[:120],
                    "device": device[:80], "capture": capture,
                    "desc": strip_html((ext.get("ImageDescription") or {}).get("value", ""))[:180],
                    "priority": 0 if capture == "phone" else (1 if capture == "camera" else 2),
                })
        items.sort(key=lambda x: (x["priority"], x["artist"], x["title"]))
        picked = items[:45]
        print(f"  open-lic={len(items)} -> picked={len(picked)} (phone={sum(x['capture']=='phone' for x in picked)}, cam={sum(x['capture']=='camera' for x in picked)})", flush=True)

        def dl(pair):
            idx, it = pair
            ext = ".png" if it["mime"] == "image/png" and not it["is_thumb"] else ".jpg"
            fname = f"{label}_{idx:03d}{ext}"
            path = ROOT / fname
            for attempt in range(3):
                try:
                    r = requests.get(it["url"], headers=HEADERS, timeout=25)
                    if r.status_code == 429:
                        time.sleep(2 + attempt * 2)
                        continue
                    r.raise_for_status()
                    raw = r.content
                    sha256 = hashlib.sha256(raw).hexdigest()
                    if sha256 in EXISTING_SHA256:
                        return None
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                        if min(im.size) < 200:
                            return None
                    if not it["is_thumb"] and it["sha1"] and hashlib.sha1(raw).hexdigest() != it["sha1"]:
                        return None
                    path.write_bytes(raw)
                    return [fname, label, it["title"], it["query"], it["artist"], it["page_url"],
                            it["license"], it["license_url"], it["capture"], it["device"],
                            "SHA-1 verified" if not it["is_thumb"] else "thumb decode+SHA256", sha256, it["desc"]]
                except Exception:
                    time.sleep(0.7)
            return None

        saved = []
        with ThreadPoolExecutor(3) as pool:
            for res in pool.map(dl, enumerate(picked)):
                if res:
                    saved.append(res)
        print(f"  saved={len(saved)}", flush=True)
        rows.extend(saved)

    out_csv = ROOT / "credits.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "label", "title", "category", "artist", "page_url", "license",
                    "license_url", "capture", "device", "integrity", "sha256", "description"])
        w.writerows(rows)

    # Render contact sheets
    out_dir = Path("phase1/wm_sheets_t2")
    out_dir.mkdir(parents=True, exist_ok=True)
    by_label = {}
    for r in rows:
        by_label.setdefault(r[1], []).append(r)
    COLS, ROWS, TW, TH, LH = 5, 5, 220, 220, 26
    for label, ls in sorted(by_label.items()):
        for start in range(0, len(ls), COLS * ROWS):
            chunk = ls[start:start + COLS * ROWS]
            sheet = Image.new("RGB", (COLS * TW, ROWS * (TH + LH)), (248, 246, 240))
            draw = ImageDraw.Draw(sheet)
            for idx, r in enumerate(chunk):
                c, rr = idx % COLS, idx // COLS
                x0, y0 = c * TW, rr * (TH + LH)
                try:
                    with Image.open(ROOT / r[0]) as im:
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        im.thumbnail((TW - 6, TH - 6))
                        sheet.paste(im, (x0 + (TW - im.width) // 2, y0 + (TH - im.height) // 2))
                except Exception:
                    pass
                tag = "P" if r[8] == "phone" else ("C" if r[8] == "camera" else "?")
                num = r[0].split("_")[1].split(".")[0]
                bg = (22, 80, 56) if tag == "P" else ((55, 75, 110) if tag == "C" else (110, 100, 90))
                draw.rectangle([x0 + 2, y0 + TH, x0 + TW - 2, y0 + TH + LH - 2], fill=bg)
                draw.text((x0 + 8, y0 + TH + 5), f"{num} [{tag}] {r[3].replace('intitle:','')[:20]}", fill=(255, 255, 255))
            sp = out_dir / f"{label}_{start // (COLS * ROWS)}.jpg"
            sheet.save(sp, quality=88)
            print(f"sheet {sp}")

if __name__ == "__main__":
    main()
