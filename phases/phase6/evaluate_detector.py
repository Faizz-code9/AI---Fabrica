"""Compare the website's fixed threshold with one validation-selected alternative."""
from pathlib import Path
from datetime import datetime
from bisect import bisect_left
import re
import json

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".runtime" / "phase63"
CLASSES = {1: "hole", 3: "stain"}
BASE = (.35, .35)


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x+w, u+s)-max(x, u))*max(0, min(y+h, v+t)-max(y, v))
    return area / (w*h+s*t-area) if area else 0


def score(rows, thresholds):
    limits = dict(zip(CLASSES, thresholds))
    counts = {k: [0, 0, 0] for k in CLASSES}
    negatives = alarms = 0
    for row in rows:
        targets = {k: [] for k in CLASSES}
        for k, x, y, w, h in row["truth"]:
            if k in targets:
                targets[k].append((x-w/2, y-h/2, w, h))
        # Match staging's rounded confidence sort, then cap at 12 across both classes.
        predictions = sorted((b for b in row["boxes"] if b[1] > limits[b[0]]),
                             key=lambda b: round(b[1], 3), reverse=True)[:12]
        if not any(targets.values()):
            negatives += 1
            alarms += bool(predictions)
        for k, _, *box in predictions:
            overlap, idx = max(((iou(box, t), i) for i, t in enumerate(targets[k])),
                               default=(0, -1))
            if overlap >= .5:
                targets[k].pop(idx)
                counts[k][0] += 1
            else:
                counts[k][1] += 1
        for k in targets:
            counts[k][2] += len(targets[k])
    result = dict(images=len(rows), negative_images=negatives, flagged_negatives=alarms)
    for k, (tp, fp, fn) in counts.items():
        result[CLASSES[k]] = dict(tp=tp, fp=fp, fn=fn,
            precision=round(tp/max(tp+fp, 1), 5), recall=round(tp/max(tp+fn, 1), 5),
            f1=round(2*tp/max(2*tp+fp+fn, 1), 5))
    result["macro_f1"] = round(sum(result[c]["f1"] for c in CLASSES.values())/2, 5)
    return result


def load(name, n):
    rows = [json.loads(s) for s in (CACHE / (name+".jsonl")).read_text().splitlines()]
    assert len(rows) == len({r["file"] for r in rows}) == n
    assert len({r["weights"] for r in rows}) == 1
    return rows


def eligible(candidate, base):
    return (candidate["flagged_negatives"] <= base["flagged_negatives"] and
            all(candidate[c]["precision"] >= base[c]["precision"] - .03
                for c in CLASSES.values()))


def select(val):
    base = score(val, BASE)
    selected, best = BASE, base
    grid = [i / 100 for i in range(10, 61, 5)]
    for hole in grid:
        for stain in grid:
            trial = score(val, (hole, stain))
            if eligible(trial, base) and trial["macro_f1"] > best["macro_f1"]:
                selected, best = (hole, stain), trial
    return selected, dict(baseline=base, candidate=best)


def capture_audit():
    """Flag possible capture-session overlap without assuming item identity."""
    def times(split):
        for path in (HERE/"fabrid_data/images"/split).glob("*.jpg"):
            match = re.search(r"IMG_(\d{8}_\d{6})", path.name)
            if match:
                yield datetime.strptime(match[1], "%Y%m%d_%H%M%S")
    train = sorted(times("train"))
    test = list(times("test"))
    close = 0
    for timestamp in test:
        i = bisect_left(train, timestamp)
        nearby = train[max(i-1, 0):i+1]
        close += any(abs((timestamp-t).total_seconds()) <= 60 for t in nearby)
    return dict(train_timestamps=len(train), test_timestamps=len(test), within_60s=close)


def main():
    val = load("val", 495)
    selected, comparison = select(val)
    results = dict(weights=val[0]["weights"], baseline=BASE, candidate=selected, val=comparison)
    results["capture_audit"] = capture_audit()
    print("Validation", selected, comparison, flush=True)
    test = load("test", 475)
    jpeg = load("test_jpeg82", 475)
    assert [(r["file"], r["truth"]) for r in test] == [(r["file"], r["truth"]) for r in jpeg]
    for name, rows in (("test", test), ("test_jpeg82", jpeg)):
        assert rows[0]["weights"] == results["weights"]
        results[name] = dict(baseline=score(rows, BASE), candidate=score(rows, selected))
        print(name, results[name])
    (HERE / "operating_points.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
