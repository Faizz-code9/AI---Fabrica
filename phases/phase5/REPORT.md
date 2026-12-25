# Textile Loop AI pilot report

24 December 2026 · [Demo guide](DEMO.md) · [Presentation](Textile_Loop_AI_Pilot.pptx) · [Model card](MODEL.md)

**25 December update.** The presentation covers the fabric pilot. Staging now also offers [experimental hole and stain checks](../phase6/REPORT.md). The timing below predates the additional detector.

**Decision — demonstrate v4 locally and keep the current live model.** On the same 49 catalogue images, v4 identified five more supported samples correctly and made one additional false suggestion. All three false suggestions were Chiffon labelled Satin. That error matters because a user may choose a project based on the wrong fabric.

## What the studio does

A user uploads a close-up or captures a square camera image. The studio can suggest Denim, Lace, Satin or Velvet. The user confirms or corrects the style, enters the usable width and height, and checks the condition. Ten styles are available manually. Each has five project guides. The studio checks each cut in both orientations and shows the user how to position it. The user still needs to check stretch, pile and grain before cutting.

## Architecture

```mermaid
flowchart TD
  A[HTML5 and Tailwind studio] --> B[Camera or file upload]
  B --> C[FastAPI /scan on staging port 8766]
  C --> D{Image quality acceptable?}
  D -->|No| E[Retake or select manually]
  D -->|Yes| F[224 x 224 crop and normalization]
  F --> G[Marqo FashionCLIP v4 and linear classifier]
  G --> H{Supported match passes screening?}
  H -->|No| E
  H -->|Yes| I[Review up to three suggestions]
  E --> J[User selects style]
  I --> J
  J --> K[Check condition and usable dimensions]
  K -->|Ready| L[Check both orientations against five guides]
  K -->|Needs attention| M[Clean or repair first]
  L --> N[Fitting projects or scrap advice]
  C --> O[Staging SQLite for account history]
```

The browser and guide catalogue are shared. Staging uses separate accounts and cookies. The server records scan results and timestamps without retaining uploaded photos. The live service on port 8765 uses the original INT8 model. See the [rollout guide](../phase4/ROLLOUT_GUIDE.md).

## Training and evaluation

The [dataset audit](../phase1/split_audit.md) covered 2,148 files. The pilot used 698 images from 198 proxy groups split into 601 training, 37 validation and 60 test images. Grouping reduces related-image leakage but cannot guarantee that every physical item is unique. Only one pilot test image had phone EXIF, and it was unsupported.

The team adapted a pretrained visual encoder and trained a five-class head. The fifth class represents unsupported inputs. Neither the extra training epoch nor the six-image expansion improved validation. Both reached 24/28 supported successes and 2/9 false suggestions against v4 at 26/28 and 1/9. See the [trial review](../phase2/V5_REVIEW.md).

### Matched comparisons

A supported success requires the correct first suggestion. A withheld answer counts as a miss. A false suggestion means an unsupported input received a fabric prediction. Lower is better in the last two columns.

| Set | Live correct | v4 correct | Live false suggestions | v4 false suggestions |
|---|---:|---:|---:|---:|
| Catalogue | 24/34 | 29/34 (85.3%) | 2/15 | 3/15 (20.0%) |
| Pilot test | 23/44 | 43/44 (97.7%) | 0/16 | 2/16 (12.5%) |
| Galaxy A34 diagnostic (1st, 44 items) | 1/20 | 18/20 (90.0%) | 2/24 | 0/24 (0%) |
| [Galaxy A34 diagnostic (2nd, 26 screened)](../phase3/PHONE_CHECK.md) | 2/8 Denim (`18/26` incl. rejections) | **7/8 Denim (`23/26` incl. rejections)** | 2/18 (`11.1%`) | 2/18 (`11.1%`, Corduroy→Denim) |

The [paired results](../phase3/paired_metrics.json) and [class confusion matrices](../phase3/MATCHED_CLASSES.md) use 49 common catalogue items (`41/49` overall for v4 vs. `37/49` baseline). An earlier 30/35 result included an extra Lace entry. Both phone diagnostics cover only Denim among supported styles. Four follow-up [style alternatives](../phase3/STYLE_REVIEW.md) scored `23–25/28` on unmodified validation vs. v4 at `26/28`, so v4 was retained. These sets answer different questions and should stay separate.

Synthetic blur reduced validation successes from 26/28 to 18/28. Eight images received no suggestion and two Velvet images were called Satin. Warm CPU measurements on the test machine reached 180.2 ms median and 201.6 ms at the 95th percentile. See the [evaluation report](../phase3/EVAL_REPORT.md) for conditions.

## Release criteria

- Collect 287 more independent phone examples. The [unscored reserve](../phase3/phone_review/README.md) holds one Denim, three Lace and nine Other images across three batches. The remaining quotas are 49 Denim, 47 Lace, 50 Satin, 50 Velvet and 91 Other. Keep them out of training and threshold selection.
- Freeze both configurations and score the same photos. Target at least 85% correct overall on supported inputs, at least 80% per style and at most 10% false suggestions on unsupported inputs. Catalogue Denim reached 6/8 and both catalogue and pilot exceeded the false suggestion limit.
- Run the [real camera and sewing checks](../phase4/PRACTICAL_QA.md). Staging HTTP and browser tests passed, including simulated camera flows, five viewport widths and 350 sizing checks across 50 guides. Physical fit remains unverified.

## Data and credits

The pilot includes 410 [TC7 images from Rahman et al.](https://doi.org/10.17632/m2h53zr39s.1), 179 [FabNet-3k images from Isadchenko Yevhen](https://github.com/kolon3d-prog/FabNet-3k) under CC BY 4.0, 79 Wikimedia Commons images, 23 Flickr images and seven from The Met. The 156 matched TC7 negatives were used only for training. Kaggle phone examples were used only for diagnostics.

Use the [dataset card](../phase1/DATASET_CARD.md), [source register](../phase1/source_register.csv) and [manifest](../phase1/manifest.csv) to trace files and usage terms. Individual credits accompany [open images](../phase1/open/credits.csv), [Commons](../phase1/wikimedia/credits.csv), [additional Commons images](../phase1/wikimedia_t2/credits.csv) and phone batches [one](../phase3/phone_review/credits.csv) and [two](../phase3/phone_review/batch2/credits.csv). Retain attribution and review source permissions before distributing any images.
