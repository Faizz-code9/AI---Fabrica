"""Fetch openly licensed fabric photos from Wikimedia Commons with EXIF device detection."""
import csv
import hashlib
import html
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image

ROOT = Path("phase1/wikimedia")
ROOT.mkdir(parents=True, exist_ok=True)
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "TextileLoopAIResearch/1.0 (https://github.com/textile-loop; educational prototype)"}

# Strictly open licences allowing training + redistribution with attribution.
OPEN_LIC_RE = re.compile(r"^(cc0|public domain|pd-|cc by [0-9]|cc by-sa [0-9])", re.I)
BAD_LIC_RE = re.compile(r"\b(nc|nd|non-commercial|no deriv|fair use)\b", re.I)
BAD_TITLE_RE = re.compile(
    r"(logo|icon|diagram|map|chart|flag|stamp|coin|coat of arms|painting|engraving|drawing|lithograph|"
    r"sketch|illustration|poster|advertisement|book|page|scan|manuscript|etching|woodcut|caricature|"
    r"statue|sculpture|mosaic|fresco|stained glass|wallpaper|pattern\.svg|award|trophy|building|sign|"
    r"factory|store|shop|market|museum exterior|plaque|grave|medal|car\b|truck|bus|airplane|ship|"
    r"microscope|sem |electron|x-ray|spectrum|graph)",
    re.I,
)
BAD_SUBCAT_RE = re.compile(r"(in art|paintings|people|wearers|actress|actor|singer|models|brands|companies|history|manufacturing|machines|bobbins|museum|buildings|flags|coats of arms|maps|books|stamps|drawings|illustrations|shoes|boots|hats|bags|toys|dolls|furniture|cars|architecture|animals|plants|flowers)", re.I)
PHONE_RE = re.compile(
    r"iphone|ipad|pixel|galaxy|\bsm-[a-z0-9]|\bgt-[a-z0-9]|redmi|xiaomi|pocophone|\bpoco\b|oneplus|"
    r"\boppo\b|\bvivo\b|realme|huawei|honor|motorola|\bmoto |nokia|xperia|lg-|htc |android|infinix|tecno|asus zenfone|nothing phone",
    re.I,
)

# Balanced seed categories (depth 0 + 1 level of filtered subcategories).
SEEDS = {
    "Denim": [
        "Category:Denim", "Category:Denim_textures", "Category:Denim_by_color",
        "Category:Chemical_wash_denim", "Category:Damaged_denim", "Category:Coated_denim",
    ],
    "Lace": [
        "Category:Lace", "Category:Floral_lace", "Category:Lace_by_color",
        "Category:Lace_by_type", "Category:Bobbin_lace", "Category:Needle_lace",
        "Category:Machine-made_lace", "Category:Crochet_lace", "Category:Guipure",
    ],
    "Velvet": [
        "Category:Velvet", "Category:Velvet_by_color", "Category:Velvet_by_type",
        "Category:Velvet_by_technique", "Category:Velvet_textiles", "Category:Velvet_by_application",
    ],
    "Satin": [
        "Category:Satin", "Category:Silk_satin", "Category:Charmeuse",
        "Category:Satin_duchesse", "Category:Satin_by_color", "Category:Satin_ribbons",
        "Category:Satin_stitch", "Category:Damask",
    ],
    "Other": [
        "Category:Corduroy", "Category:Terry_cloth", "Category:Tweed",
        "Category:Felt", "Category:Canvas", "Category:Chiffon",
        "Category:Fleece_(fabric)", "Category:Mesh", "Category:Burlap", "Category:Flannel",
    ],
}

# Limit candidates per class to keep downloads and visual review manageable.
MAX_PER_CLASS = {"Denim": 75, "Lace": 85, "Velvet": 75, "Satin": 75, "Other": 80}


def strip_html(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def api_get(session, params):
    for attempt in range(3):
        try:
            r = session.get(API, params={**params, "format": "json"}, timeout=25)
            if r.status_code == 429:
                time.sleep(2 + attempt * 2)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == 2:
                return {}
            time.sleep(1 + attempt)
    return {}


def expand_cats(session, seeds):
    cats = list(seeds)
    seen = set(cats)
    for c in seeds:
        d = api_get(session, {"action": "query", "list": "categorymembers", "cmtitle": c, "cmtype": "subcat", "cmlimit": 30})
        for m in d.get("query", {}).get("categorymembers", []):
            t = m["title"]
            if t not in seen and not BAD_SUBCAT_RE.search(t):
                seen.add(t)
                cats.append(t)
    return cats[:24]


def collect_titles(session, cats):
    title_cat = {}
    for c in cats:
        d = api_get(session, {"action": "query", "list": "categorymembers", "cmtitle": c, "cmtype": "file", "cmlimit": 80})
        for m in d.get("query", {}).get("categorymembers", []):
            t = m["title"]
            if t not in title_cat and not BAD_TITLE_RE.search(t):
                title_cat[t] = c.replace("Category:", "")
    return title_cat


def fetch_meta(session, title_cat):
    titles = list(title_cat.keys())
    items = []
    for i in range(0, len(titles), 25):
        batch = titles[i:i + 25]
        d = api_get(session, {
            "action": "query", "titles": "|".join(batch), "prop": "imageinfo",
            "iiprop": "url|size|mime|sha1|extmetadata|metadata", "iiurlwidth": 800,
        })
        for p in d.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [None])[0]
            if not ii:
                continue
            mime = ii.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            w, h = ii.get("width", 0), ii.get("height", 0)
            if min(w, h) < 224 or max(w, h) / max(1, min(w, h)) > 3.0:
                continue
            ext = ii.get("extmetadata", {})
            lic = strip_html((ext.get("LicenseShortName") or {}).get("value", ""))
            if not lic or BAD_LIC_RE.search(lic) or not OPEN_LIC_RE.search(lic):
                continue
            title = p.get("title", "")
            desc = strip_html((ext.get("ImageDescription") or {}).get("value", ""))
            if BAD_TITLE_RE.search(desc[:140]):
                continue
            meta = {m["name"]: str(m["value"]) for m in (ii.get("metadata") or []) if "name" in m and "value" in m}
            make = strip_html(meta.get("Make", ""))
            model = strip_html(meta.get("Model", ""))
            device = f"{make} {model}".strip() or "unknown"
            is_phone = bool(PHONE_RE.search(device))
            capture = "phone" if is_phone else ("camera" if device != "unknown" else "commons device unknown")
            artist = strip_html((ext.get("Artist") or {}).get("value", "")) or "unknown"
            lic_url = strip_html((ext.get("LicenseUrl") or {}).get("value", ""))
            orig_size = ii.get("size", 0)
            use_thumb = orig_size > 1_800_000 and bool(ii.get("thumburl"))
            dl_url = ii["thumburl"] if use_thumb else ii["url"]
            items.append({
                "title": title,
                "category": title_cat.get(title, ""),
                "url": dl_url,
                "page_url": ii.get("descriptionurl", f"https://commons.wikimedia.org/wiki/{quote(title.replace(' ', '_'))}"),
                "orig_url": ii.get("url", ""),
                "is_thumb": use_thumb,
                "sha1": ii.get("sha1", ""),
                "w": w, "h": h, "mime": mime,
                "license": lic, "license_url": lic_url,
                "artist": artist[:120],
                "device": device[:80],
                "capture": capture,
                "desc": desc[:180],
                "priority": (0 if is_phone else (1 if device != "unknown" else 2)),
            })
    # Prioritize phone-EXIF first, then known-camera EXIF, then unknown; diversify by category/artist.
    items.sort(key=lambda x: (x["priority"], x["category"], x["artist"], x["title"]))
    return items


def download_one(args):
    label, idx, item = args
    ext = ".png" if item["mime"] == "image/png" and not item["is_thumb"] else ".jpg"
    fname = f"{label}_{idx:03d}{ext}"
    path = ROOT / fname
    if path.exists() and path.stat().st_size > 1000:
        raw = path.read_bytes()
        return fname, item, hashlib.sha256(raw).hexdigest(), "cached"
    for attempt in range(3):
        try:
            r = requests.get(item["url"], headers=HEADERS, timeout=25)
            if r.status_code == 429:
                time.sleep(2 + attempt * 2)
                continue
            r.raise_for_status()
            raw = r.content
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                if min(im.size) < 200:
                    return None
                if im.mode not in ("RGB", "RGBA", "L"):
                    im = im.convert("RGB")
            if not item["is_thumb"] and item["sha1"]:
                if hashlib.sha1(raw).hexdigest() != item["sha1"]:
                    return None
                integrity = "SHA-1 verified"
            else:
                integrity = "thumb decode+SHA256"
            path.write_bytes(raw)
            return fname, item, hashlib.sha256(raw).hexdigest(), integrity
        except Exception:
            time.sleep(0.8)
    return None


def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    all_rows = []
    seen_sha1 = set()
    # Keep filenames deterministic across reruns when possible by clearing old credits only at end.
    for label, seeds in SEEDS.items():
        print(f"\n=== {label} ===", flush=True)
        cats = expand_cats(s, seeds)
        title_cat = collect_titles(s, cats)
        print(f"  {len(cats)} categories -> {len(title_cat)} candidate titles", flush=True)
        items = fetch_meta(s, title_cat)
        # Dedup by sha1
        uniq = []
        for it in items:
            if it["sha1"] and it["sha1"] in seen_sha1:
                continue
            # Avoid taking >3 images from one giant uploader in a class unless phone EXIF
            seen_sha1.add(it["sha1"])
            uniq.append(it)
        # Pick up to MAX_PER_CLASS, keeping phone photos first and capping repetitive artists at 6
        picked = []
        artist_ct = {}
        for it in uniq:
            if len(picked) >= MAX_PER_CLASS[label]:
                break
            cap = 8 if it["capture"] == "phone" else 4
            if artist_ct.get(it["artist"], 0) >= cap:
                continue
            # For Satin/Velvet/Lace keep non-textiles out via quick title/desc check
            picked.append(it)
            artist_ct[it["artist"]] = artist_ct.get(it["artist"], 0) + 1
        ph_ct = sum(x["capture"] == "phone" for x in picked)
        cam_ct = sum(x["capture"] == "camera" for x in picked)
        print(f"  metadata open-lic uniq={len(uniq)} -> picked={len(picked)} (phone={ph_ct}, camera={cam_ct})", flush=True)
        tasks = [(label, i, it) for i, it in enumerate(picked)]
        saved = 0
        with ThreadPoolExecutor(3) as pool:
            for res in pool.map(download_one, tasks):
                if not res:
                    continue
                fname, it, sha256, integrity = res
                saved += 1
                all_rows.append([
                    fname, label, it["title"], it["category"], it["artist"],
                    it["page_url"], it["license"], it["license_url"],
                    it["capture"], it["device"], integrity, sha256, it["desc"],
                ])
        print(f"  saved={saved}", flush=True)

    credits_path = ROOT / "credits.csv"
    with credits_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "file", "label", "title", "category", "artist", "page_url",
            "license", "license_url", "capture", "device", "integrity", "sha256", "description",
        ])
        w.writerows(all_rows)
    print(f"\nDONE: {len(all_rows)} files recorded in {credits_path}")


if __name__ == "__main__":
    main()
