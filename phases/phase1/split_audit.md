# Phase 1 v4 Split Audit

**Status:** Schema-complete internal pilot split frozen (SHA-256 verified) with preprocessing flags and EXIF-verified phone & camera subset. **Not** a full-scale source-independent phone evaluation split (see [DATASET_CARD.md](DATASET_CARD.md)).

- **Manifest:** `phase1/manifest.csv` (23 columns — full strict schema parity with plan)
- **Manifest SHA-256 (v4):** `d68fc96eaa0d4e88b3042e89730958d974692546f068e6ecafa5bbab9dc5d270` (recorded in `phase1/manifest.sha256`)
- **Version history:**
  - `v1` (`1dad3ba7...89`): 463 pilot files, 97 groups, 0 verified phone items.
  - `v2` (`02b1549a...fa`): 542 pilot files, 152 groups, 30 phone-EXIF (added 79 Wikimedia).
  - `v3` (`44e2909b...53`): 542 pilot files, 156 groups (split `wm:unknown` groups), added `image_id`, `near_dup_group`, `color_mode`, `exif_orientation`, `aspect_ratio`, `app_quality_warning`, and `ImageOps.exif_transpose()` orientation normalization.
  - v4 added 156 reviewed TC7 Other images to training. Validation and pilot test counts stayed fixed.
- **Builder:** `build_phase1.py` (seed `1024`, using `phase1/wikimedia_curated.json` and `phase1/tc7_other_curated.json`)
- **Integrity check:** `python phase1_status.py --full` passed (`File hashes verified.`).

## Audit totals

| Status / split | Files | Proxy groups | Group share | Phone-EXIF | Notes |
|---|---:|---:|---:|---:|---|
| `train` | 601 | 148 | 74.7% | 20 | Damped class-balanced weights (`120.2`/class) |
| `validation` | 37 | 28 | 14.1% | 9 | Weight `0.0` |
| `pilot_test` | 60 | 22 | 11.1% | 1 | Weight `0.0` |
| **Pilot subtotal** | **698** | **198** | **100.0%** | **30** | **21 distinct phone models + 49 camera-EXIF** |
| `diagnostic` | 219 | — | — | — | Historical sets strictly held out (`FabNet` 121, `Kaggle` 44, `Spot` 30, `DTD` 24) |
| `excluded` | 1,231 | — | — | — | Augmented views, Wikimedia rejections, publisher reserve, duplicates, quality/label exclusions |
| **Total audited** | **2,148** | — | — | — | **2,145 unique `image_id`s** (3 exact byte-duplicate pairs excluded) |

## Split distribution by class

| Split | Denim | Lace | Satin | Velvet | Other | Total | Proxy groups | Phone-EXIF | Train weight/class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 273 | 36 | 40 | 25 | 227 | 601 | 148 | 20 | 120.2 |
| `validation` | 7 | 8 | 8 | 5 | 9 | 37 | 28 | 9 | 0.0 |
| `pilot_test` | 20 | 9 | 9 | 6 | 16 | 60 | 22 | 1 | 0.0 |
| **Total pilot** | **300** | **53** | **57** | **36** | **252** | **698** | **198** | **30** | — |

### Phone-EXIF breakdown by split and class

- `train` (20): Denim 7, Lace 4, Velvet 2, Satin 2, Other 5 (**every class represented!**)
- `validation` (9): Denim 2, Lace 5, Satin 1, Other 1
- `pilot_test` (1): Other 1 (note: phone recall is therefore best tracked on `validation` + external Kaggle diagnostic, not `pilot_test` alone)

## Manifest schema (23 columns)

`image_id`, `path`, `source`, `original_id`, `source_label`, `label`, `group`, `reason`, `license`, `capture`, `device`, `sha256`, `phash`, `near_dup_group`, `size`, `color_mode`, `exif_orientation`, `aspect_ratio`, `app_quality_warning`, `integrity`, `split`, `train_weight`, `status`.

## Preprocessing readiness flags (verified inside pilot)

Phase 2 trainers **must** load images defensively via `ImageOps.exif_transpose(im).convert('RGB')` — all 12 flagged pilot items are explicitly recorded in `manifest.csv`:

| Flag | Count | Affected pilot files | Action in Phase 2 |
|---|---:|---|---|
| `color_mode != 'RGB'` | 1 | `phase1/met/Lace_220049.jpg` (`L`, `600×177`, `train`) | Always `.convert('RGB')` |
| `exif_orientation != 1` | 1 | `phase1/wikimedia_t2/Satin_013.jpg` (`ori=0`, corrupt EXIF, `train`) | Always `ImageOps.exif_transpose()` |
| `aspect_ratio > 2.2` | 5 | `met/Lace_213017` (`val`, 2.3), `met/Lace_214410` (`train`, 2.69), `met/Lace_214411` (`train`, 3.55), `met/Lace_220049` (`train`, 3.39), `wm/Velvet_016` (`train`, 2.22) | Note center-crop vs. resize distortion in Phase 2 |
| `app_quality_warning` (`gray.mean() < 18`) | 6 | `visual_pilot/Velvet_05` (`train`), `visual_pilot/Velvet_10` (`pilot_test`), `fabnet/Velvet_009` (`train`), `fabnet/Velvet_010` (`pilot_test`), `fabnet/Satin_006` (`train`), `wikimedia/Denim_005` (`train`, phone) | Report metrics **with and without** `quality()` gate; revisit threshold in `P2.5` |

## Leakage and overlap checks

| Check | Result |
|---|---|
| `train` ∩ `validation` (proxy groups) | **0** |
| `train` ∩ `pilot_test` (proxy groups) | **0** |
| `validation` ∩ `pilot_test` (proxy groups) | **0** |
| `train` ∩ `validation` / `pilot_test` (SHA-256) | **0** |
| Pilot ∩ historical diagnostics / publisher reserve (SHA-256) | **0** |
| Pilot internal perceptual hash conflicts (`d ≤ 6`) | **0** |
| `near_dup_group` components (`nd_001`–`nd_010`) | 10 pairs in `overlap.csv`; 4 `train` anchors link to excluded twins (`pilot` has **0** internal pairs) |

Full per-split × source × capture × label counts are saved in [coverage.csv](coverage.csv). Exclusion counts are saved in [exclusions.csv](exclusions.csv).
