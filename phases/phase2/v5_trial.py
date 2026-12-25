"""One additional epoch from v4. No test split access for fitting or selection."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase2.p2_4_clip_lora import ClipDS, LABELS, load_csv, seed_all, CLIP_MEAN, CLIP_STD
from phase3.stress_validation import main as stress
from phase4.fp32_backend import StagingModel, CKPT_PATH

DATA = ROOT / "phase1"
REVIEW = DATA / "v5_review"
CONTROL = "--control" in sys.argv
OUT = ROOT / "phase2" / ("v5_control" if CONTROL else "v5_trial")
WEIGHTS = OUT / "candidate.pt"
ALLOWED = {"fab:Garnet", "fab:Swiss Dot", "fab:Sammi", "fab:Sandwashed", "fab:White Crinkle"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    if sha(DATA/"manifest.csv") != "d68fc96eaa0d4e88b3042e89730958d974692546f068e6ecafa5bbab9dc5d270":
        raise ValueError("Review changes to v4 before running this trial")
    manifest = load_csv(DATA/"manifest.csv")
    rows = [r for r in manifest if r["split"] == "train"]
    known = {r["sha256"] for r in manifest}
    queue = {r["file"]: r for r in load_csv(REVIEW/"queue.csv")} if not CONTROL else {}
    for r in ([] if CONTROL else load_csv(REVIEW/"review.csv")):
        if r["family"] not in ALLOWED:
            continue
        q = queue[r["file"]]
        path = REVIEW/r["file"]
        digest = sha(path)
        if (digest != q["sha256"] or digest in known or int(q["nearest_phash_distance"]) <= 6
                or q["status"] != "review" or r["decision"] != "development candidate"
                or any(r["family"][4:].lower() in x["original_id"].lower()
                       for x in manifest if x["source"] == "FabNet" and x["split"] != "train")):
            raise ValueError(path)
        known.add(digest)
        rows.append(dict(path=path.relative_to(ROOT).as_posix(), group=r["family"],
                         label=r["target"], sha256=digest))
    if len(rows) != (601 if CONTROL else 607):
        raise ValueError("Unexpected training count")
    freq = Counter((r["label"], r["group"]) for r in rows)
    mass = Counter()
    for r in rows:
        if sha(ROOT/r["path"]) != r["sha256"]:
            raise ValueError(r["path"])
        r["train_weight"] = freq[r["label"], r["group"]] ** -.5
        mass[r["label"]] += r["train_weight"]
    for r in rows:
        r["train_weight"] *= len(rows) / len(LABELS) / mass[r["label"]]
    with (OUT/"train.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, ["path","label","group","train_weight","sha256"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("Verified training files", Counter(r["label"] for r in rows), flush=True)
    return rows


def train(rows):
    seed_all(42)
    backend = StagingModel(device="cuda")
    if backend.labels != LABELS:
        raise ValueError("Checkpoint labels changed")
    net = backend.net
    net.requires_grad_(False)
    for layer in [*net.visual.transformer.resblocks[-2:], net.visual.ln_post, net.head]:
        layer.requires_grad_(True)
    net.visual.proj.requires_grad_(True)
    opt = torch.optim.AdamW([
        dict(params=[p for p in net.visual.parameters() if p.requires_grad], lr=2e-6),
        dict(params=net.head.parameters(), lr=3e-5)])
    augment = T.Compose([
        T.RandomResizedCrop(224, scale=(.7, 1), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(), T.RandomApply([T.RandomRotation((90, 90))], p=.25),
        T.ColorJitter(brightness=.45, contrast=.2, saturation=.15),
        T.RandomApply([T.GaussianBlur(9, (.5, 1.8))], p=.35),
        T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
    loader = DataLoader(ClipDS(rows, augment, True), batch_size=16, shuffle=True)
    scaler = torch.amp.GradScaler("cuda")
    net.train()
    for i, (x, y, weight) in enumerate(loader, 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss = torch.nn.functional.cross_entropy(net(x.cuda()), y.cuda(), reduction="none",
                                                     label_smoothing=.03)
            loss = (loss * weight.float().cuda()).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        if i % 10 == 0 or i == len(loader):
            print(f"Batch {i}/{len(loader)}", flush=True)
    torch.save(dict(labels=LABELS, state_dict=net.cpu().state_dict(), parent=sha(CKPT_PATH),
                    training_sha256=sha(OUT/"train.csv")), WEIGHTS)


if __name__ == "__main__":
    baseline = json.loads((ROOT/"phase3/validation_stress.json").read_text())
    if baseline["checkpoint"] != sha(CKPT_PATH) or baseline["split_sha256"] != sha(DATA/"validation.csv"):
        raise ValueError("Baseline or validation split changed")
    OUT.mkdir(exist_ok=True)
    if not WEIGHTS.exists():
        train(prepare())
    result = stress(WEIGHTS, OUT/"stress.json")
    for name, counts in result["summary"].items():
        old = baseline["summary"][name]
        print(name, "correct delta", counts["correct"]-old["correct"],
              "unsupported FP delta", counts["false_suggestions"]-old["false_suggestions"])
