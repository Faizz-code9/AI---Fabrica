"""Reserve a second, disjoint sample before comparing detector configurations."""
import csv
import hashlib
from collect_external import DEST, SOURCES, collect
from session_trial import DATA, WORK

FRESH = WORK.parent / "phase65/external"


def main():
    FRESH.mkdir(parents=True, exist_ok=True)
    with (DEST/"manifest.csv").open() as f:
        previous = {r["sha256"] for r in csv.DictReader(f)}
    previous.update(hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (DATA/"images").glob("*/*.jpg"))
    rows = []
    for source in SOURCES:
        rows.extend(collect(*source, dest=FRESH, skip=8))
    kept = []
    for row in rows:
        if row[-1] not in previous:
            previous.add(row[-1])
            kept.append(row)
    with (FRESH/"manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file","label","source","member","sha256"])
        writer.writerows(kept)
    print(len(kept), "unique new photos from", len(rows))


if __name__ == "__main__":
    main()
