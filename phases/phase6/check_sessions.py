"""Read-only audit of local Phase 6.4 split membership, files and trial selection."""
import csv
import hashlib
from collections import Counter
from session_trial import WORK, GROUPS


def check():
    with (WORK/"manifest.csv").open() as f:
        rows=list(csv.DictReader(f))
    counts=Counter(r["split"] for r in rows)
    assert counts=={"train":1753,"val":217,"test":654}
    assert len({r["sha256"] for r in rows})==len(rows)
    positives=set()
    training=set()
    for row in rows:
        split=row["split"]
        assert GROUPS[row["month"]]==split and "IMG_"+row["month"] in row["file"]
        path=WORK/"images"/split/row["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        label=WORK/"labels"/split/(path.stem+".txt")
        lines=label.read_text().splitlines()
        assert len(lines)==int(row["boxes"])
        assert all(line.split()[0] in ("0","1") for line in lines)
        if split=="train":
            training.add(path.as_posix())
            if lines:
                positives.add(path.as_posix())
    focused=set((WORK/"focus_train.txt").read_text().splitlines())
    assert len(positives)==547 and len(focused)==747 and positives<=focused<=training
    with (WORK/"external/manifest.csv").open() as f:
        external=list(csv.DictReader(f))
    assert Counter(r["label"] for r in external)=={"hole":23,"clean":24,"stain":24}
    hashes={r["sha256"] for r in external}
    assert len(hashes)==71 and not hashes.intersection(r["sha256"] for r in rows)
    for r in external:
        assert hashlib.sha256((WORK/"external"/r["file"]).read_bytes()).hexdigest()==r["sha256"]
    print("PASS",counts,"focused",len(focused),"external",len(external))


if __name__=="__main__":
    check()
