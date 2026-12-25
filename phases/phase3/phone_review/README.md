# Independent phone collection

## Current unscored reserve

Across three batches, 29 originals have been reviewed. The reserve contains one Denim, three Lace and nine Other examples. Of the proposed 300 items, 287 remain. No model predictions were collected. Each reserved photo has a different credited contributor, which reduces overlap without proving physical-item independence.

### Batch 3

Eight phone originals were checked against source metadata, previous contributors, EXIF device names, exact hashes and perceptual similarity. Five passed. The Denim jacket is a whole garment. Two knitted close-ups and two towel views are unsupported items. Report close-ups separately from whole garments. See [decisions](batch3/review.csv) and [credits](batch3/credits.csv). The overalls lack a confirmed fabric label. The decorative band and multi-fabric factory photo were excluded. The reserve still needs 49 Denim, 47 Lace, 50 Satin, 50 Velvet and 91 Other photos.

Run `python scripts/collection/review_phone.py --batch3 --restore` after restoring batches 1 and 2. Use `python scripts/collection/discover_phone.py --textiles` to rerun the new metadata search. Keep originals local and retain contributor attribution and applicable licence terms.

### Batch 2

The regional Commons query returned 26 unique phone leads. Six originals were reviewed. [Three Lace photos](batch2/review.csv) passed, including Pag, Tenerife and Kurpie lace. One altar trim photo was kept for context. The denim jacket and a second Tenerife photo share contributors with development data. [Source details and licences](batch2/credits.csv) are recorded for each original. Keep the photos local and retain attribution and applicable ShareAlike terms for reuse.

Rebuild batch 1 first. Run `python scripts/collection/review_phone.py --batch2 --restore` to restore batch 2, then `python check_phone_reserve.py` to verify all batches. The verifier recomputes perceptual hashes across them. Run `python scripts/collection/discover_phone.py --regional` for the regional query cache.

Two additional leads were screened out for ordinary phone testing. [StitchingNet](https://data.mendeley.com/datasets/6tdthsjgfc/1) used a Raspberry Pi camera and the [DME defect collection](https://data.mendeley.com/datasets/4fcvnr77sb/1) used industrial microscopy.

## Batch 1

The 88 Wikimedia Commons metadata leads yielded 15 shortlisted originals for visual review. Text searches were partially unavailable. The [shortlist](shortlist.json) records the source metadata for the 15 downloaded files. [Credits](credits.csv) include the creator, original page, licence, camera model and file digest. Keep the original files local. The review sheet contains reduced previews and is excluded from Git.

### Batch 1 decisions

Five unsupported items from five contributors are reserved. Four are knits and one is a terry towel. They include a close-up, a swatch and full-item views. This sample cannot represent all unsupported inputs. 

Five contextual photos show lace, satin or velvet with museum displays, other garments or tools. They are separate from the reserve. The remaining five were excluded. The [review log](review.csv) explains each decision. Device evidence comes from the original EXIF. Fabric labels rely on contributor descriptions and visual checks. Physical identity is inferred from the depicted object and provenance.

## Reproduce and verify

Run these commands from the project root in the base environment with v4 and the 11 v5 review files present.

1. Run `python scripts/collection/review_phone.py --restore` to fetch any missing shortlisted originals, verify Commons SHA-1, and rebuild the local contact sheet and credits. Perceptual distances use the nearest earlier file among v4, the v5 review batch and this batch in filename order.
2. Run `python check_phone_reserve.py` to verify the source and local hashes, camera metadata, recorded duplicate distances, contributor separation and training manifest overlap. Recheck before each training or evaluation run. Neither command loads model weights.
3. For new leads, run `python scripts/collection/discover_phone.py --categories` or `python scripts/collection/discover_phone.py`. Keep results in a separate batch until reviewed. The broad source category is only a search hint.

Do not use these files for training or threshold selection. Freeze the comparison and sample list before scoring. Report performance by capture type, including whole garments separately from close-ups.
