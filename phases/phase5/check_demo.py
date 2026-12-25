"""Read-only local pilot checks. Run from the repository root with Python 3.11+."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from catalog import CATALOG
from check_phone_reserve import verify


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    for path in ("server.py", "screening.py", "fashionclip.py", "experiment/clip_head.npz"):
        require(digest(ROOT/path) == digest(ROOT/"phases/phase4/backup"/Path(path).name), path)
    require(len(CATALOG) == 50, "Expected 50 project guides")
    for name in ("Denim_01","Lace_00","Satin_09","Velvet_00"):
        require((ROOT/f"datasets/visual_pilot/{name}.jpg").is_file(), name)
    for name in ("index.html","auth.html","auth.js","auth.css","studio.js","studio.css",
                 "projects-a.png","projects-b.png","tailwind.js"):
        require((ROOT/"web"/name).stat().st_size > 0, name)
    stress = json.loads((ROOT/"phases/phase3/validation_stress.json").read_text())
    require(digest(ROOT/"phases/phase2/clip_lora_v4/unfreeze_last2_best.pt") == stress["checkpoint"], "Wrong v4 weights")
    require(digest(ROOT/"phases/phase1/validation.csv") == stress["split_sha256"], "Validation split changed")
    require(digest(ROOT/"phases/phase1/manifest.csv") == (ROOT/"phases/phase1/manifest.sha256").read_text().split()[0], "Manifest changed")
    results = json.loads((ROOT/"phases/phase3/paired_metrics.json").read_text())
    trial = results["holdout_49"]["predictions"]
    with (ROOT/"experiment/holdout_live.csv").open(encoding="utf-8-sig") as f:
        live = list(csv.DictReader(f))
    require([(x["image"],x["tag"]) for x in live] == [(x["image"],x["tag"]) for x in trial], "Catalogue mismatch")
    for rows, expected in ((live, (24,2)), (trial, (29,3))):
        require(len({x["image"] for x in rows})==49 and sum(x["tag"]=="Other" for x in rows)==15,"Catalogue size")
        correct = sum(x["tag"]==x["first"]!="Other" for x in rows)
        false = sum(x["tag"]=="Other" and x["first"]!="Other" for x in rows)
        require((correct,false)==expected, "Update the reported catalogue results")
    require(results["pilot_test_parity"]=={"supported_correct":"43/44","unsupported_fp":"2/16"}, "Pilot result changed")
    phone = results["kaggle_phone_parity"]
    require((phone["denim_correct"],phone["unsupported_fp"])==("18/20","0/24"), "Phone diagnostic changed")
    with zipfile.ZipFile(ROOT/"phases/phase5/Textile_Loop_AI_Pilot.pptx") as deck:
        require(deck.testzip() is None, "Damaged presentation")
        require(len(ET.fromstring(deck.read("ppt/presentation.xml")).findall(".//{*}sldId"))==15,"Slide count")
        for num in range(1,16):
            notes = ET.fromstring(deck.read(f"ppt/notesSlides/notesSlide{num}.xml"))
            headings = [t.text for t in notes.findall(".//{*}t")]
            require("Notes" in headings and "Sources" in headings and len(notes.findall(".//{*}buChar"))>=2, f"Slide {num} notes")
    print("PASS backend backups, demo files, v4 weights, reported comparisons and presentation package")
    counts = verify()
    print(f"Independent set: {sum(counts.values())} items. Public release remains pending independent scoring and physical trials.")


if __name__ == "__main__":
    main()
