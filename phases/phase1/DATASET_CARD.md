# Textile Loop AI — Phase 1 Dataset Card (v4)

**Phase 1 exit decision:** `limited pilot` (schema-complete, preprocessing-audited, ready for Phase 2; **not** full-scale production ready).
**Not approved for:** general or production phone-photo accuracy claims without a larger independent phone evaluation set.

## Version history

- **v1** (`1dad3ba7...89`): 1,417 audited, 463 pilot files, 97 groups, 0 verified phone items.
- **v2** (`02b1549a...fa`): Added 526 visually screened Wikimedia Commons candidates → **79** kept (**30 verified phone-EXIF across 21 models**, **49 camera-EXIF**), **447** rejected (`phase1/wikimedia_curated.json`). Total: 1,943 audited, 542 pilot, 152 groups.
- **v3** (`44e2909b...53`): Fixed two broad `wm:unknown` artist groups (`152 → 156` disjoint groups; group split ratios `67.9% / 17.9% / 14.1%`). Added strict manifest schema fields (`image_id`, `near_dup_group`) and preprocessing audit fields (`color_mode`, `exif_orientation`, `aspect_ratio`, `app_quality_warning`) with `ImageOps.exif_transpose()` orientation normalization — **without modifying any original image**.
- **v4** (`d68fc96e...70`, current): Fixed `TC7 = Denim` field-capture shortcut learning by extracting 205 unaugmented base photos from `TC7 train/{Cotton, Cotton MIxed, Wool, Polyester, Viscose, Silk}` (`phase1_tc7_other.py`), visually screening all 11 sheets (`phase1/tc7_other_sheets/`), and adding **156** clean non-Denim `Other` photos (excluded all `Silk`, swatch label cards, fuzzy/shiny/denim-like items; `phase1/tc7_other_curated.json`) strictly to `train` — leaving `validation` (37) and `pilot_test` (60) **100% identical** to v3. Total: **2,148** audited, **698** pilot, **198** disjoint groups (`phase1_status.py --full` passed).

## Summary counts (v4)

| Metric | Value |
|---|---:|
| Total files audited | 2,148 (2,145 unique `image_id`s) |
| Pilot files (`train` + `validation` + `pilot_test`) | 698 |
| Disjoint proxy groups in pilot | 198 |
| Verified phone-EXIF photos in pilot | **30** (21 distinct models) |
| Camera-EXIF photos in pilot | **49** |
| Preprocessing flags in pilot | `non_RGB=1`, `exif_orient!=1=1`, `aspect>2.2=5`, `app_quality_warning=6` |
| Historical diagnostics (held out, never trained on) | 219 |
| Other excluded files | 1,231 |
| Manifest SHA-256 (v4) | `d68fc96eaa0d4e88b3042e89730958d974692546f068e6ecafa5bbab9dc5d270` |

See [split_audit.md](split_audit.md) for full split distributions, leakage checks, and exclusions.

## Source and licence register

From [source_register.csv](source_register.csv):

| Source | Version | Author / origin | Licence | Training use | Redistribution | Capture | Label origin | Pilot files |
|---|---|---|---|---|---|---|---|---:|
| `FabNet` | 1.0.0 | Isadchenko Yevhen (`FabNet-3k`) | CC BY 4.0 | Pilot with credit | Credit and identify changes | Catalogue | Filename style + visual screen | 179 |
| `TC7` | 1 | Rahman et al. (`10.17632/m2h53zr39s.1`) | CC BY 4.0 | Pilot with credit | Credit and identify changes | Field, device unknown | Manual source classification (Roboflow v2) | 410 |
| `Wikimedia` | 2026-12-24 | Per `wikimedia/credits.csv` & `wikimedia_t2/credits.csv` | CC0 (8), PD (3), CC BY (22), CC BY-SA (46) | Pilot with credit | Retain author, URL, licence, SA, changes | Phone (30) / camera (49) EXIF | Category/title + visual screen | 79 |
| `Flickr` | 2026-12-24 | Per `phase1/open/credits.csv` (Openverse) | CC BY 2.0 per credits | Pilot with credit | Retain author, URL, licence, changes | Texture, device unknown | Creator title + visual screen | 23 |
| `Met` | 2026-12-24 | The Metropolitan Museum of Art (Open Access) | Public domain | Pilot | Public domain with provenance | Museum | Curatorial medium + visual screen | 7 |
| `Kaggle` | Local diagnostic | `fabricclassbd` (`fabric-classification`) | **Unknown** | **No** | **No** | Phone (Galaxy A34) | Folder label | 0 (44 diagnostic) |
| `Spot` | 1 | Sumaya et al. (`10.17632/6574nhzm8x.1`) | CC BY 4.0 | **No style labels** | Credit and identify changes | Phone (Samsung) | Defect only | 0 (30 diagnostic) |
| `DTD` | Partition 1 | Cimpoi et al. (Hugging Face mirror) | **Unverified** | **No** | **No** | Mixed | Texture only | 0 (24 diagnostic) |

> **Share-Alike note:** 46 of the 79 Wikimedia pilot images carry `CC BY-SA` (`2.0`/`2.5`/`3.0`/`4.0`). Any redistributed copy or modified image dataset containing them must preserve attribution, URLs, licences, and Share-Alike terms.

## Coverage vs. planning targets

Pilot phone images have already been used in development or diagnostics. The final evaluation needs a separate set of fresh items. File counts and proxy groups do not establish physical-item counts.

| Label | Pilot total | Train | Val | Pilot test | Phone-EXIF | Proxy groups | Scale target (originals) | Final eval target (phone) | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Denim | 300 | 273 | 7 | 20 | 9 | 16 | 300–500 | ≥50 | Meets total count, but 254/300 from 4 TC7 groups; −50 phone eval |
| Lace | 53 | 36 | 8 | 9 | 9 | 38 | 300–500 | ≥50 | −247 originals; −50 phone eval |
| Satin | 57 | 40 | 8 | 9 | 3 | 20 | 300–500 | ≥50 | −243 originals; −50 phone eval |
| Velvet | 36 | 25 | 5 | 6 | 2 | 21 | 300–500 | ≥50 | −264 originals; −50 phone eval |
| Other | 252 | 227 | 9 | 16 | 7 | 104 | diverse hard negatives | ≥100 | −100 phone eval |

## Known biases and limitations

1. **Limited phone-photo volume:** v2 introduces 30 EXIF-verified phone photos across 21 models, which removes the zero-phone blind spot for pilot checks — but `Velvet` (2) and `Satin` (3) phone counts are too small for statistically reliable phone accuracy claims.
2. **Domain mix:** `FabNet` catalogue photos still represent 179/698 pilot files (and all non-Wikimedia `Satin`/`Velvet` files), while `TC7` represents 254/273 training Denim photos.
3. **Homonym filtering & label noise:** Wikimedia category/title queries returned many non-fabric homonyms (e.g., Renault "Black Velvet" car interiors, "Charmeuse" fountains, "Organza" barges), all caught and rejected via visual contact sheets (`phase1/wm_sheets/`, `phase1/wm_sheets_t2/`).
4. **Weak physical-item grouping:** Artist/family/date proxy groups prevent known duplicates across splits, but physical swatch IDs remain unavailable.
5. **Dark fabric exposure:** Prior holdout testing (`experiment/REPORT.md`) flagged dark velvet rejections from `gray.mean() < 18` in `screening.py`. Include dark fabrics explicitly in Phase 2/3 threshold review.

## Prohibited data (never used for training)

- Generated project preview sprites (`web/projects-a.png`, `web/projects-b.png`)
- App user uploads (photos are never saved by `server.py`)
- Unknown-licence Kaggle files (`phone_test/kaggle/`)
- Defect-only Mendeley photos without style labels (`phone_test/mendeley/`)
- Unverified-licence texture datasets (`texture_check/` / DTD)
- Any file in `evaluation/`, `holdout/`, or `TC7` publisher reserve

## Integrity and reproduction

```powershell
# Read-only check (manifest SHA-256, split exports, leakage, balance)
python phase1_status.py

# Same plus SHA-256 verification of all 2,148 files
python phase1_status.py --full

# Re-render Wikimedia contact sheets
python make_review_sheets.py

# Rebuild manifest (do NOT run if keeping Phase 1 v4 frozen)
python build_phase1.py
```

## Future expansion leads (for Phase 3 independent phone test after v4)

- **Own collected smartphone dataset** (fastest path to ≥50 distinct physical items per class across controlled lighting, folds, dark fabrics, and hard negatives).
- **Roboflow Universe `fabricclassifiertask/fabric-classification`** (CC BY 4.0) and **`fabricdataset-nqhts/fabricclassv2`** (CC BY 4.0 — verify no overlap with `TC7`).
- **StitchingNet** (Kaggle; vision-sensor capture, associated paper lists CC BY-NC 4.0 — verify non-commercial terms before use).
- **TextileNet** (`github.com/hahashu/TextileNet`, arXiv:2301.06160) — MIT code / CC BY 4.0 paper, but underlying images are **web-scraped under original copyrights**; hold out from redistribution.
