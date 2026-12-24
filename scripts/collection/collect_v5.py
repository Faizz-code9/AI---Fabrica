"""Stage a small FabNet review batch without writing to v4 or any evaluation split."""
import csv
import hashlib
import zipfile
import zlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
import sample_visual as archive


def main():
    root = archive.root = Path("phase1/v5_review")
    root.mkdir(exist_ok=True)
    with open("phase1/manifest.csv", encoding="utf-8-sig") as f:
        old = list(csv.DictReader(f))
    used = {Path(r["original_id"]).name for r in old if r["source"] == "FabNet"}
    hashes = {r["sha256"] for r in old}
    phashes = [int(r["phash"], 16) for r in old]
    prefixes = ("Garnet Polyester Chiffon", "Sammi Sky Ombre Polyester Chiffon",
                "Polyester Swiss Dot Chiffon", "Black Stretch Silk Chiffon",
                "Chocolate Crinkled Silk Chiffon", "Ginger Root Stretch Silk Chiffon",
                "Oscar de la Renta White Crinkle Silk Chiffon", "Purple Solid Silk Chiffon",
                "19mm Sandwashed Satin", "Mystic Burgundy Solid Polyester Satin")
    rows = []
    with zipfile.ZipFile("legacy/fabnet_index.bin") as index:
        entries = [e for e in index.infolist() if Path(e.filename).name not in used
                   and Path(e.filename).name.startswith(prefixes) and e.filename.endswith(".jpg")]
        if "--prefetch" in sys.argv:
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(archive.save, [(f"{e.CRC:08x}.jpg", e) for e in reversed(entries)]))
            return
        for entry in entries:
            name = Path(entry.filename).name
            key = f"{entry.CRC:08x}.jpg"
            archive.save((key, entry))
            path = root / key
            raw = path.read_bytes()
            if zlib.crc32(raw) != entry.CRC:
                raise ValueError(key)
            sha = hashlib.sha256(raw).hexdigest()
            with Image.open(path) as im:
                img = ImageOps.exif_transpose(im)
                gray = np.asarray(img.convert("L").resize((32, 32)), float)
                values = dctn(gray, norm="ortho")[:8, :8].flatten()[1:]
                ph = int.from_bytes(np.packbits(values > np.median(values)).tobytes(), "big")
            distance = min((ph ^ x).bit_count() for x in phashes)
            status = "exclude" if sha in hashes or distance <= 6 or min(img.size) < 150 else "review"
            hashes.add(sha)
            phashes.append(ph)
            rows.append([key, entry.filename, sha, distance, status])
            print(key, name, distance, status, flush=True)
    with (root / "queue.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "FabNet_1.0.0_original", "sha256", "nearest_phash_distance", "status"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
