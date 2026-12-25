# Textile Loop AI · Original presentation checklist

25 December 2026 · [Original slides](presentations/Textile_Loop_AI_Updated_Editable.pptx) · [Demo walkthrough](../phases/phase5/DEMO.md)

| Slide | Goal | Current implementation | Evidence or remaining check |
|---|---|---|---|
| 6–9 | Recognize the visible fabric category | Denim, Lace, Satin and Velvet suggestions. Ten styles can be chosen manually. Users can correct the first match. | A photograph cannot confirm fibre composition. |
| 7, 11 | Prepare labelled images and fine-tune a model | 601 training, 37 validation and 60 pilot test images. Marqo FashionCLIP was fine-tuned with a five-class head. | [Data audit](../phases/phase1/split_audit.md). The encoder is a visual transformer. The original CNN proposal was revised. |
| 12, 13, 15 | Capture, validate, preprocess and retry | Camera and upload, quality checks, normalized crop, retry and manual entry. | Chrome simulation covers upload, denial and camera capture. Verify a physical camera in different lighting. |
| 9, 13, 15 | Recommend projects by style, size and condition | Filter by confirmed style. Try both cut orientations. For damage, measure one intact rectangle. Pause if cleaning or repair is needed. Offer a collage if no cut fits. | [Studio rules](../web/studio.js) and [50 guides](../catalog.py). |
| 13, 15 | Explain results | Show the first match and confirmed style, dimensions, fitting cuts, illustrated steps, supplies, time and download. | The largest fitting cut appears first. Equal areas favor shorter projects. Remaining area is a geometric estimate and may consist of separate scraps. |
| 14 | Measure classification performance | [Accuracy, precision, recall and confusion matrices](../phases/phase3/MATCHED_CLASSES.md) for the same 49 images across both models. | Fresh phone coverage remains incomplete. Three unsupported Chiffon photos were called Satin. |
| 14 | Evaluate recommendation suitability and usability | Each project can receive its own helpfulness vote. Automated tests check sizes, rotations, ranking, corrections and account flows. | [Physical checks](../phases/phase4/PRACTICAL_QA.md) and participant trials remain open. Automated votes are excluded from human evidence. |

## Fabric confirmation and sizing

Select a style to see a short visual or tactile check. These clues help users review a prediction and do not establish fibre composition. Enter the usable width and height in centimetres to see the fitting project count. Selecting cleaning or repair hides the count until the piece is ready. See the [classifier comparison](../phases/phase3/STYLE_REVIEW.md) for the latest model decision.

## Participant trial

Use a known scrap. Ask the participant to scan it, correct the style if necessary, identify the largest intact rectangle, enter the measurements, choose a project and reopen it from saved guides. Avoid coaching until the participant is stuck. Record a trial code, device, actual and suggested styles, condition, usable size, chosen cut and any help needed. Check the paper pattern against the scrap before cutting. Ask whether the project is useful and what made the task difficult. Keep trial images out of model training.

| Trial code | Device and light | Actual / predicted / confirmed | Condition and usable size | Chosen project and orientation | Fits physically? | Completed unaided? | Feedback |
|---|---|---|---|---|---|---|---|
| Pending | | | | | | | |

The optional damage detector is a prompt to inspect the fabric. Its performance is separate from the fabric classifier. The user determines the condition.
