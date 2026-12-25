"""P2.3 PyTorch CUDA fine-tuning for MobileNetV2 & EfficientNetB0 on Phase 1 v3.
Runs inside conda env 'aifabric' (RTX 2050 GPU). Writes strictly under phase2/.
Never modifies server.py, experiment/, or phase1/.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "phase2"
LABELS = ["Denim", "Lace", "Satin", "Velvet", "Other"]
L2I = {l: i for i, l in enumerate(LABELS)}
SEED = 42


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_kaggle():
    manifest = json.loads((ROOT / "phone_test/kaggle/manifest.json").read_text(encoding="utf-8"))
    rows, seen = [], set()
    for ref in manifest:
        src_lbl = ref.split("/")[1]
        p = ROOT / "phone_test/kaggle" / f"{src_lbl}_{Path(ref).name}"
        if not p.exists():
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        rows.append({
            "path": p.relative_to(ROOT).as_posix(),
            "label": "Denim" if src_lbl == "denim" else "Other",
            "group": f"kaggle:{p.stem}",
            "train_weight": "0",
        })
    return rows


def dark_quality(path: Path, dark_thresh: float = 18.0) -> str:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if min(im.size) < 150:
            return "Image too small"
        gray = np.asarray(ImageOps.fit(im.convert("L"), (224, 224)), dtype=float)
    if gray.mean() < dark_thresh or gray.mean() > 242:
        return "Very dark or bright image"
    center = gray[1:-1, 1:-1]
    lap = 4 * center - gray[2:, 1:-1] - gray[:-2, 1:-1] - gray[1:-1, 2:] - gray[1:-1, :-2]
    if lap.var() < 4:
        return "Little visible detail"
    return ""


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def letterbox(im: Image.Image, size: int = 224) -> Image.Image:
    w, h = im.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = im.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (128, 128, 128))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class FabricDS(Dataset):
    def __init__(self, rows, tfm, resize_mode="center_crop"):
        self.rows = rows
        self.tfm = tfm
        self.resize_mode = resize_mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        im = open_rgb(ROOT / r["path"])
        if self.resize_mode == "letterbox":
            im = letterbox(im, 224)
        x = self.tfm(im)
        return x, L2I[r["label"]], float(r.get("train_weight", 1.0) or 1.0), idx


def build_model(arch: str, n_cls: int = 5):
    if arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, n_cls))
        ft_blocks = list(m.features[-4:])
        head_params = list(m.classifier.parameters())
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, n_cls))
        ft_blocks = list(m.features[-3:])
        head_params = list(m.classifier.parameters())
    else:
        raise ValueError(arch)
    return m, ft_blocks, head_params


def eval_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    sup = yt != "Other"
    unsup = ~sup
    sc, st = int(np.sum((yp == yt) & sup)), int(np.sum(sup))
    fp, ut = int(np.sum((yp != "Other") & unsup)), int(np.sum(unsup))
    shown = yp != "Other"
    shown_ok = int(np.sum((yp == yt) & shown))
    rep = classification_report(yt, yp, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "n": int(len(yt)),
        "macro_recall_5cls": round(float(balanced_accuracy_score(yt, yp)), 4),
        "macro_f1_5cls": round(float(f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)), 4),
        "supported_correct": f"{sc}/{st}",
        "supported_acc": round(sc / max(1, st), 4),
        "unsupported_false_pos": f"{fp}/{ut}",
        "unsupported_fp_rate": round(fp / max(1, ut), 4),
        "suggestion_rate": round(float(np.sum(shown)) / max(1, len(yt)), 4),
        "shown_precision": round(shown_ok / max(1, int(np.sum(shown))), 4),
        "per_class": {l: {"precision": round(rep[l]["precision"], 4), "recall": round(rep[l]["recall"], 4), "f1": round(rep[l]["f1-score"], 4), "support": int(rep[l]["support"])} for l in LABELS},
        "confusion_matrix": confusion_matrix(yt, yp, labels=LABELS).tolist(),
    }


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, preds, truth = [], [], []
    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        out = model(x)
        p = torch.softmax(out, dim=-1).cpu().numpy()
        probs.append(p)
        preds.extend([LABELS[i] for i in p.argmax(axis=1)])
        truth.extend([LABELS[int(i)] for i in y])
    return truth, preds, np.concatenate(probs, axis=0)


def apply_gate(rows, preds, q_map):
    return ["Other" if q_map[r["path"]] else p for r, p in zip(rows, preds)]


def write_confusion(path: Path, cm):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["actual\\pred", *LABELS])
        for lbl, row in zip(LABELS, cm):
            w.writerow([lbl, *row])


def write_preds(path: Path, rows, rp, gp, probs, q_map):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "actual", "raw_pred", "gated_pred", "max_prob", "quality_warning"])
        for r, r_p, g_p, pv in zip(rows, rp, gp, probs):
            w.writerow([r["path"], r["label"], r_p, g_p, f"{float(pv.max()):.4f}", q_map[r["path"]]])


def run_one(arch: str, resize_mode: str = "center_crop", tag: str = "", s1_epochs=12, s2_epochs=18, batch_size=24):
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"{arch}_{resize_mode}" + (f"_{tag}" if tag else "")
    run_dir = OUT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Training {run_name} on {device} ===", flush=True)

    train_rows = load_csv(ROOT / "phase1/train.csv")
    val_rows = load_csv(ROOT / "phase1/validation.csv")
    test_rows = load_csv(ROOT / "phase1/pilot_test.csv")
    kaggle_rows = load_kaggle()

    q18 = {r["path"]: dark_quality(ROOT / r["path"], 18.0) for r in val_rows + test_rows + kaggle_rows}
    q10 = {r["path"]: dark_quality(ROOT / r["path"], 10.0) for r in val_rows + test_rows + kaggle_rows}

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if resize_mode == "center_crop":
        tr_geom = [transforms.RandomResizedCrop(224, scale=(0.55, 1.0), ratio=(0.8, 1.25))]
        ev_geom = [transforms.Resize(256), transforms.CenterCrop(224)]
    else:
        tr_geom = [transforms.RandomAffine(degrees=20, translate=(0.06, 0.06), scale=(0.85, 1.15), fill=128)]
        ev_geom = []

    train_tfm = transforms.Compose([
        *tr_geom,
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20) if resize_mode == "center_crop" else transforms.Lambda(lambda x: x),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tfm = transforms.Compose([*ev_geom, transforms.ToTensor(), transforms.Normalize(mean, std)])

    tr_loader = DataLoader(FabricDS(train_rows, train_tfm, resize_mode), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(FabricDS(val_rows, eval_tfm, resize_mode), batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(FabricDS(test_rows, eval_tfm, resize_mode), batch_size=batch_size, shuffle=False, num_workers=0)
    ka_loader = DataLoader(FabricDS(kaggle_rows, eval_tfm, resize_mode), batch_size=batch_size, shuffle=False, num_workers=0)

    model, ft_blocks, head_params = build_model(arch, len(LABELS))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def fit_stage(stage_name, epochs, optimizer, scheduler, patience):
        best_score = (-1.0, -1.0)
        best_state = None
        bad = 0
        hist = []
        for ep in range(1, epochs + 1):
            model.train()
            if stage_name == "head_only":
                # Keep BN running stats frozen during head-only warmup.
                for m in model.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
            tot_loss, tot_w = 0.0, 0.0
            for x, y, w, _ in tr_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                w = w.to(device, non_blocking=True, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss_vec = criterion(logits, y)
                    loss = (loss_vec * w).sum() / (w.sum() + 1e-8)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tot_loss += float(loss.item()) * float(w.sum().item())
                tot_w += float(w.sum().item())
            if scheduler:
                scheduler.step()
            yt, yp, _ = predict(model, va_loader, device)
            m = eval_metrics(yt, yp)
            key = (m["macro_recall_5cls"], -m["unsupported_fp_rate"])
            tr_loss = round(tot_loss / max(1e-8, tot_w), 4)
            hist.append([stage_name, ep, tr_loss, m["macro_recall_5cls"], m["macro_f1_5cls"], m["supported_acc"], m["unsupported_fp_rate"]])
            if key > best_score:
                best_score = key
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            if ep == 1 or ep % 3 == 0 or bad == 0:
                print(f"  [{stage_name}] ep={ep:02d} loss={tr_loss:.3f} val_macroR={m['macro_recall_5cls']*100:5.1f}% sup={m['supported_correct']} unsup_FP={m['unsupported_false_pos']}", flush=True)
            if bad >= patience:
                print(f"  [{stage_name}] early stop at ep={ep}", flush=True)
                break
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return hist, best_score

    # Stage 1: Head only
    for p in model.parameters():
        p.requires_grad = False
    for p in head_params:
        p.requires_grad = True
    opt1 = torch.optim.AdamW(head_params, lr=1.5e-3, weight_decay=1e-2)
    hist1, s1_best = fit_stage("head_only", s1_epochs, opt1, None, patience=6)

    def evaluate_all():
        res = {}
        for name, loader, rows in [("validation", va_loader, val_rows), ("pilot_test", te_loader, test_rows), ("kaggle_phone", ka_loader, kaggle_rows)]:
            yt, rp, probs = predict(model, loader, device)
            gp18 = apply_gate(rows, rp, q18)
            gp10 = apply_gate(rows, rp, q10)
            res[name] = {"raw": eval_metrics(yt, rp), "gated_q18": eval_metrics(yt, gp18), "gated_q10": eval_metrics(yt, gp10)}
        return res

    s1_metrics = evaluate_all()
    s1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "resize_mode": resize_mode, "labels": LABELS, "state_dict": s1_state}, run_dir / "stage1_head.pt")

    # Stage 2: Unfreeze upper feature blocks with low LR + cosine schedule
    for blk in ft_blocks:
        for p in blk.parameters():
            p.requires_grad = True
    ft_params = [p for blk in ft_blocks for p in blk.parameters()]
    opt2 = torch.optim.AdamW([
        {"params": ft_params, "lr": 1.0e-4},
        {"params": head_params, "lr": 3.0e-4},
    ], weight_decay=2e-2)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=s2_epochs)
    hist2, s2_best = fit_stage("finetune_upper", s2_epochs, opt2, sch2, patience=7)
    s2_metrics = evaluate_all()

    # Pick whichever stage scored better on validation ONLY.
    chosen = "stage2_finetune_upper" if s2_best >= s1_best else "stage1_head_only"
    if chosen == "stage1_head_only":
        model.load_state_dict({k: v.to(device) for k, v in s1_state.items()})
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"arch": arch, "resize_mode": resize_mode, "labels": LABELS, "chosen": chosen, "state_dict": final_state}, run_dir / "best_model.pt")

    # Save predictions and confusion matrices for the chosen model
    for name, loader, rows in [("validation", va_loader, val_rows), ("pilot_test", te_loader, test_rows), ("kaggle_phone", ka_loader, kaggle_rows)]:
        yt, rp, probs = predict(model, loader, device)
        gp18 = apply_gate(rows, rp, q18)
        write_preds(run_dir / f"{name}_preds.csv", rows, rp, gp18, probs, q18)
        write_confusion(run_dir / f"{name}_confusion_raw.csv", eval_metrics(yt, rp)["confusion_matrix"])
        write_confusion(run_dir / f"{name}_confusion_gated.csv", eval_metrics(yt, gp18)["confusion_matrix"])

    # Warm GPU and CPU latency (single-image inference)
    dummy = torch.randn(1, 3, 224, 224)
    def bench(dev):
        m_b = model.to(dev).eval()
        x_b = dummy.to(dev)
        with torch.no_grad():
            for _ in range(5):
                _ = m_b(x_b)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts = []
            for _ in range(30):
                t = time.perf_counter()
                _ = m_b(x_b)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1000.0)
        return {"median": round(float(np.median(ts)), 2), "p95": round(float(np.percentile(ts, 95)), 2)}

    gpu_lat = bench(device) if device.type == "cuda" else None
    cpu_lat = bench(torch.device("cpu"))

    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["stage", "epoch", "train_loss", "val_macro_recall", "val_macro_f1", "val_sup_acc", "val_unsup_fp_rate"])
        w.writerows(hist1 + hist2)

    out_metrics = {
        "arch": arch, "resize_mode": resize_mode, "chosen": chosen,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "latency_ms": {"gpu": gpu_lat, "cpu": cpu_lat},
        "stage1_head_only": s1_metrics,
        "stage2_finetune_upper": s2_metrics,
        "chosen_metrics": s2_metrics if chosen == "stage2_finetune_upper" else s1_metrics,
    }
    (run_dir / "config.json").write_text(json.dumps({
        "arch": arch, "resize_mode": resize_mode, "seed": SEED, "labels": LABELS,
        "s1_epochs": s1_epochs, "s2_epochs": s2_epochs, "batch_size": batch_size,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "manifest_sha256": (ROOT / "phase1/manifest.sha256").read_text().split()[0],
    }, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(out_metrics, indent=2), encoding="utf-8")

    print(f"  => CHOSEN={chosen} | CPU={cpu_lat['median']}ms | GPU={gpu_lat['median'] if gpu_lat else 'n/a'}ms", flush=True)
    for sp in ("validation", "pilot_test", "kaggle_phone"):
        d_raw = out_metrics["chosen_metrics"][sp]["raw"]
        d_g = out_metrics["chosen_metrics"][sp]["gated_q18"]
        print(f"    {sp:12} raw     | sup={d_raw['supported_correct']:>5} ({d_raw['supported_acc']*100:5.1f}%) | unsup_FP={d_raw['unsupported_false_pos']:>5} ({d_raw['unsupported_fp_rate']*100:5.1f}%) | macroR={d_raw['macro_recall_5cls']*100:5.1f}%", flush=True)
        print(f"    {sp:12} q18     | sup={d_g['supported_correct']:>5} ({d_g['supported_acc']*100:5.1f}%) | unsup_FP={d_g['unsupported_false_pos']:>5} ({d_g['unsupported_fp_rate']*100:5.1f}%) | macroR={d_g['macro_recall_5cls']*100:5.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mobilenet_v2", "efficientnet_b0", "all"], default="all")
    ap.add_argument("--resize", choices=["center_crop", "letterbox", "both"], default="center_crop")
    args = ap.parse_args()
    archs = ["mobilenet_v2", "efficientnet_b0"] if args.arch == "all" else [args.arch]
    modes = ["center_crop", "letterbox"] if args.resize == "both" else [args.resize]
    for a in archs:
        for m in modes:
            run_one(a, m)


if __name__ == "__main__":
    main()
