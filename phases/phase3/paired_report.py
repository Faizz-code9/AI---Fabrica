"""Rebuild the slide 14 comparison from the two matched prediction logs."""
from pathlib import Path
from collections import Counter
import csv
import json

HERE = Path(__file__).resolve().parent
LABELS = ("Denim", "Lace", "Satin", "Velvet", "Other")


def summarize(rows):
    counts = Counter((r["tag"], r["first"]) for r in rows)
    if any(k not in LABELS for pair in counts for k in pair):
        raise ValueError("Unexpected label")
    lines = ["| Actual / first prediction | " + " | ".join(LABELS) + " | Precision | Recall |",
             "|---|" + "---:|" * 7]
    for k in LABELS:
        hits = counts[k,k]
        actual = sum(counts[k,j] for j in LABELS)
        calls = sum(counts[j,k] for j in LABELS)
        precision = f"{hits/calls:.1%}" if calls else "—"
        recall = f"{hits/actual:.1%}" if actual else "—"
        lines.append(f"| {k} | " + " | ".join(str(counts[k,j]) for j in LABELS)
                     + f" | {precision} | {recall} |")
    correct = sum(counts[k,k] for k in LABELS[:-1])
    withheld = counts["Other","Other"]
    n = len(rows)
    unsupported = sum(counts["Other",j] for j in LABELS)
    lines.extend(["", f"Overall accuracy was {correct+withheld}/{n} ({(correct+withheld)/n:.1%}). "
                  f"Supported styles scored {correct}/{n-unsupported} ({correct/(n-unsupported):.1%}). "
                  f"Unsupported photos received a suggestion in {unsupported-withheld}/{unsupported} cases."])
    return lines


def main():
    with (HERE.parents[1]/"experiment/holdout_live.csv").open(encoding="utf-8-sig") as f:
        baseline = list(csv.DictReader(f))
    trial = json.loads((HERE/"paired_metrics.json").read_text())["holdout_49"]["predictions"]
    expected = {r["image"]:r["tag"] for r in baseline}
    if len(expected)!=49 or any(len(rows)!=49 or {r["image"]:r["tag"] for r in rows}!=expected
                               for rows in (baseline,trial)):
        raise ValueError("Expected 49 distinct matched photos and identical ground truth")
    lines = ["# Fabric recognition on 49 matched catalogue photos", "",
             "Rows show the actual style. Columns count the first prediction. Other in a prediction "
             "column means the scanner withheld a suggestion. A withheld answer counts as a miss "
             "on a supported style and a correct rejection on an unsupported photo.", "",
             "Precision measures how often a prediction was correct. Recall measures how often "
             "the model recognized a given style. The comparison excludes the extra Lace entry "
             "from the older 50-image report. These repeatedly reviewed images cannot establish "
             "accuracy on new phone photos.", ""]
    for name, rows in (("Staging v4",trial),("Original baseline",baseline)):
        lines.extend(["## "+name,"",*summarize(rows),""])
    lines.extend(["[Staging predictions](paired_metrics.json) · "
                  "[Baseline predictions](../../experiment/holdout_live.csv) · "
                  "[Rebuild this table](paired_report.py)",""])
    (HERE/"MATCHED_CLASSES.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
