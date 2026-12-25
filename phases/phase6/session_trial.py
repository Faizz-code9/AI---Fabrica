"""Build a separate, date-grouped two-class pilot. Never load the FabriD checkpoint."""
import csv
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DATA = HERE / "fabrid_data"
WORK = HERE.parents[1] / ".runtime" / "phase64"
GROUPS = {"202605":"test", "202607":"train", "202608":"train", "202611":"val"}


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    records = []
    hashes = set()
    for path in sorted((DATA/"images").glob("*/*.jpg")):
        match = re.search(r"IMG_(\d{6})\d{2}_\d{6}", path.name)
        if not match:
            continue
        month = match[1]
        split = GROUPS[month]
        label = DATA/"labels"/path.parent.name/(path.stem+".txt")
        lines = []
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            cls, *coords = line.split()
            if cls in ("1","3"):
                assert len(coords)==4 and all(0<=float(x)<=1 for x in coords)
                lines.append(" ".join(["0" if cls=="1" else "1", *coords]))
        image = path.read_bytes()
        digest = hashlib.sha256(image).hexdigest()
        assert digest not in hashes
        hashes.add(digest)
        filename = path.parent.name+"_"+path.name
        for kind in ("images","labels"):
            (WORK/kind/split).mkdir(exist_ok=True,parents=True)
        dest = WORK/"images"/split/filename
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
            dest.write_bytes(image)
        (WORK/"labels"/split/(dest.stem+".txt")).write_text("\n".join(lines))
        records.append((split, month, filename, digest, len(lines)))
        if len(records)%500==0:
            print("Prepared",len(records))
    for split, count in (("train",1753),("val",217),("test",654)):
        names = {r[2] for r in records if r[0]==split}
        assert len(names)==count and names=={p.name for p in (WORK/"images"/split).glob("*.jpg")}
    with (WORK/"manifest.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["split","month","file","sha256","boxes"])
        writer.writerows(records)
    (WORK/"data.yaml").write_text(f"path: {WORK.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [hole, stain]\n")


def train():
    from ultralytics import YOLO
    import torch
    assert torch.cuda.is_available()
    print("GPU",torch.cuda.get_device_name())
    model = YOLO(str(HERE/"yolov8n.pt"))
    model.train(data=str(WORK/"data.yaml"), epochs=5, imgsz=416, batch=12, device=0,
                workers=0, freeze=10, amp=True, seed=606, plots=False, verbose=False,
                project=str(WORK/"runs"), name="pilot", close_mosaic=1)
    print("Best checkpoint",model.trainer.best)
    (WORK/"pilot_checkpoint.txt").write_text(str(model.trainer.best.relative_to(WORK)))


if __name__ == "__main__":
    prepare()
    train()
