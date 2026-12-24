"""P2.4 Partial fine-tuning (LoRA & last-2-block LP-FT) of Marqo FashionCLIP on RTX 2050.
Uses Phase 1 v4 (601 train, 37 val, 60 pilot_test) + read-only kaggle_phone (44).
Runs inside conda env 'aifabric'. Never touches live app, experiment/, or phase1/.
"""
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "phase2"
LABELS = ["Denim", "Lace", "Satin", "Velvet", "Other"]
L2I = {l: i for i, l in enumerate(LABELS)}
ACTIVE = ["Denim", "Lace", "Velvet", "Satin"]
NEGATIVE = ["flower", "building", "food", "car", "animal", "landscape", "electronics", "paper", "wood", "metal"]
EXCLUDED = ["Corduroy", "Fleece", "Mesh", "Chiffon", "Knitted", "terry cloth"]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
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
            "source_label": src_lbl,
            "train_weight": "0",
        })
    return rows


def dark_quality(path: Path, dark_thresh: float = 10.0) -> str:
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


def open_clip_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (224, 224), Image.Resampling.BICUBIC)


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    sup, unsup = yt != "Other", yt == "Other"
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
        "supported_ci95": wilson_ci(sc, st),
        "unsupported_false_pos": f"{fp}/{ut}",
        "unsupported_fp_rate": round(fp / max(1, ut), 4),
        "unsupported_fp_ci95": wilson_ci(fp, ut),
        "suggestion_rate": round(float(np.sum(shown)) / max(1, len(yt)), 4),
        "shown_precision": round(shown_ok / max(1, int(np.sum(shown))), 4),
        "per_class": {l: {"precision": round(rep[l]["precision"], 4), "recall": round(rep[l]["recall"], 4), "f1": round(rep[l]["f1-score"], 4), "support": int(rep[l]["support"])} for l in LABELS},
        "confusion_matrix": confusion_matrix(yt, yp, labels=LABELS).tolist(),
    }


def apply_policy(probs, feats, cls_names, text_matrix, q_warns, margin=0.0):
    other_i = cls_names.index("Other")
    preds = []
    for p_vec, v, qw in zip(probs, feats, q_warns):
        if qw:
            preds.append("Other")
            continue
        sem = text_matrix @ v
        bi = int(sem.argmax())
        if len(ACTIVE) <= bi < len(ACTIVE) + len(NEGATIVE):
            preds.append("Other")
            continue
        sp = sorted([(p_vec[i], cls_names[i]) for i in range(len(cls_names)) if cls_names[i] != "Other"], reverse=True)
        top_p, top_lbl = sp[0]
        p_o = p_vec[other_i]
        preds.append(top_lbl if (top_lbl in ACTIVE and top_p >= p_o and (top_p - p_o) >= margin) else "Other")
    return preds


class ClipDS(Dataset):
    def __init__(self, rows, tfm=None, train_mode=False):
        self.rows = rows
        self.tfm = tfm
        self.train_mode = train_mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        im = open_rgb(ROOT / r["path"]) if self.train_mode else open_clip_rgb(ROOT / r["path"])
        x = self.tfm(im)
        return x, L2I[r["label"]], float(r.get("train_weight", 1.0) or 1.0)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0, drop: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.drop = nn.Dropout(drop)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


class ClipClassifier(nn.Module):
    def __init__(self, visual, head_w: np.ndarray, head_b: np.ndarray, cls_names):
        super().__init__()
        self.visual = visual
        # Align head rows to LABELS order
        order = [cls_names.index(l) for l in LABELS]
        self.head = nn.Linear(head_w.shape[1], len(LABELS))
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(head_w[order].astype(np.float32)))
            self.head.bias.copy_(torch.from_numpy(head_b[order].astype(np.float32)))

    def encode(self, x):
        f = self.visual(x)
        return F.normalize(f.float(), dim=-1)

    def forward(self, x):
        return self.head(self.encode(x))


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    feats, probs, truth = [], [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            f = model.encode(x)
            logits = model.head(f)
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        feats.append(f.cpu().numpy())
        probs.append(p)
        truth.extend([LABELS[int(i)] for i in y])
    return truth, np.concatenate(feats, axis=0), np.concatenate(probs, axis=0)


def write_confusion(path: Path, cm):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["actual\\pred", *LABELS])
        for lbl, row in zip(LABELS, cm):
            w.writerow([lbl, *row])


def main():
    t0 = time.time()
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"P2.4 on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    fp32_dir = OUT / "clip_fp32_v4"
    lora_dir = OUT / "clip_lora_v4"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_csv(ROOT / "phase1/train.csv")
    val_rows = load_csv(ROOT / "phase1/validation.csv")
    test_rows = load_csv(ROOT / "phase1/pilot_test.csv")
    kaggle_rows = load_kaggle()

    q10 = {r["path"]: dark_quality(ROOT / r["path"], 10.0) for r in val_rows + test_rows + kaggle_rows}
    q18 = {r["path"]: dark_quality(ROOT / r["path"], 18.0) for r in val_rows + test_rows + kaggle_rows}

    eval_tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0), ratio=(0.85, 1.18), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.04),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD),
    ])

    tr_eval_ld = DataLoader(ClipDS(train_rows, eval_tfm, False), batch_size=32, shuffle=False)
    va_ld = DataLoader(ClipDS(val_rows, eval_tfm, False), batch_size=32, shuffle=False)
    te_ld = DataLoader(ClipDS(test_rows, eval_tfm, False), batch_size=32, shuffle=False)
    ka_ld = DataLoader(ClipDS(kaggle_rows, eval_tfm, False), batch_size=32, shuffle=False)
    tr_ld = DataLoader(ClipDS(train_rows, train_tfm, True), batch_size=16, shuffle=True)

    # Load trainable Marqo FashionCLIP checkpoint once
    base_model, _, _ = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionCLIP")
    tokenizer = open_clip.get_tokenizer("hf-hub:Marqo/marqo-fashionCLIP")
    base_model = base_model.to(device).eval()

    # Encode text negative-prompt matrix with fp32 open_clip text encoder
    prompt_list = (
        ["a photo of " + s + " fabric" for s in ACTIVE]
        + ["a photo of " + s for s in NEGATIVE]
        + ["a photo of " + s + " fabric" for s in EXCLUDED]
    )
    with torch.no_grad():
        toks = tokenizer(prompt_list).to(device)
        t_feat = base_model.encode_text(toks)
        text_matrix = F.normalize(t_feat.float(), dim=-1).cpu().numpy()

    # --- Stage 0: Extract frozen fp32 embeddings + check parity vs ONNX int8 ---
    @torch.no_grad()
    def extract_all(loader):
        out = []
        for x, _, _ in loader:
            f = base_model.encode_image(x.to(device))
            out.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)

    X_tr = extract_all(tr_eval_ld)
    X_val = extract_all(va_ld)
    X_te = extract_all(te_ld)
    X_ka = extract_all(ka_ld)

    # Parity across all 60 pilot_test images vs cached quantized ONNX vectors
    onnx_cache = np.load(OUT / "features/clip_v4.npz", allow_pickle=False)
    onnx_map = {str(p): v for p, v in zip(onnx_cache["paths"], onnx_cache["vectors"])}
    cos_vals = [float(np.dot(X_te[i], onnx_map[r["path"]])) for i, r in enumerate(test_rows)]
    print(f"Parity fp32 vs ONNX int8 (pilot_test n=60): min={min(cos_vals):.4f} median={np.median(cos_vals):.4f} max={max(cos_vals):.4f}", flush=True)

    y_tr = np.array([r["label"] for r in train_rows])
    w_tr = np.array([float(r["train_weight"]) for r in train_rows])
    y_val = [r["label"] for r in val_rows]
    y_te = [r["label"] for r in test_rows]
    y_ka = [r["label"] for r in kaggle_rows]

    clf = LogisticRegression(C=30.0, max_iter=1000, random_state=SEED).fit(X_tr, y_tr, sample_weight=w_tr)
    cls_names = [str(c) for c in clf.classes_]
    np.savez(fp32_dir / "model_C30_weighted.npz", labels=clf.classes_, weights=clf.coef_, bias=clf.intercept_)

    fp32_results = {
        "parity_fp32_vs_onnx_int8": {
            "n": len(cos_vals), "min": round(min(cos_vals), 4),
            "median": round(float(np.median(cos_vals)), 4), "max": round(max(cos_vals), 4),
        },
        "configs": {},
    }
    def eval_probs(tag, probs_dict, feats_dict, cls_order, margin, store):
        entry = {}
        for sp, r_s, y_s in [("validation", val_rows, y_val), ("pilot_test", test_rows, y_te), ("kaggle_phone", kaggle_rows, y_ka)]:
            preds = apply_policy(probs_dict[sp], feats_dict[sp], cls_order, text_matrix, [q10[r["path"]] for r in r_s], margin=margin)
            entry[sp] = eval_metrics(y_s, preds)
            if sp == "kaggle_phone":
                ct = Counter((r["source_label"], p) for r, p in zip(r_s, preds))
                entry["kaggle_breakdown"] = {src: {p: ct[(src, p)] for _, p in sorted(ct) if _ == src} for src in sorted({k[0] for k in ct})}
        store[tag] = entry
        print(f"\n[{tag}] (q10)", flush=True)
        for sp in ("validation", "pilot_test", "kaggle_phone"):
            d = entry[sp]
            print(f"  {sp:12} | sup={d['supported_correct']:>5} ({d['supported_acc']*100:5.1f}%) CI={d['supported_ci95']} | FP={d['unsupported_false_pos']:>5} ({d['unsupported_fp_rate']*100:5.1f}%) | prec={d['shown_precision']*100:5.1f}% | F1={d['macro_f1_5cls']*100:5.1f}%", flush=True)
        print("  kaggle breakdown:", entry["kaggle_breakdown"], flush=True)

    f_dict = {"validation": X_val, "pilot_test": X_te, "kaggle_phone": X_ka}
    p_dict = {
        "validation": clf.predict_proba(X_val),
        "pilot_test": clf.predict_proba(X_te),
        "kaggle_phone": clf.predict_proba(X_ka),
    }
    eval_probs("fp32_frozen_C30_m0", p_dict, f_dict, cls_names, 0.0, fp32_results["configs"])
    eval_probs("fp32_frozen_C30_m0.15", p_dict, f_dict, cls_names, 0.15, fp32_results["configs"])
    eval_probs("fp32_frozen_C30_m0.30", p_dict, f_dict, cls_names, 0.30, fp32_results["configs"])
    write_confusion(fp32_dir / "pilot_test_confusion_m0.15.csv", fp32_results["configs"]["fp32_frozen_C30_m0.15"]["pilot_test"]["confusion_matrix"])
    write_confusion(fp32_dir / "kaggle_confusion_m0.15.csv", fp32_results["configs"]["fp32_frozen_C30_m0.15"]["kaggle_phone"]["confusion_matrix"])
    (fp32_dir / "metrics.json").write_text(json.dumps(fp32_results, indent=2), encoding="utf-8")

    # Cache fp32 embeddings for fast reuse in Phase 3 / ONNX parity checks
    np.savez_compressed(OUT / "features/clip_fp32_v4.npz",
                        tr_x=X_tr, val_x=X_val, te_x=X_te, ka_x=X_ka, text_matrix=text_matrix)

    # Save initial clean visual state_dict for running two isolated LP-FT strategies
    init_visual_state = {k: v.detach().cpu().clone() for k, v in base_model.visual.state_dict().items()}
    del base_model
    torch.cuda.empty_cache()

    def run_lpft(mode: str, epochs: int, enc_lr: float, head_lr: float):
        seed_all(SEED)
        m_full, _, _ = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionCLIP")
        visual = m_full.visual
        visual.load_state_dict(init_visual_state)
        del m_full
        for p in visual.parameters():
            p.requires_grad = False

        enc_params = []
        if mode == "lora_last4":
            for blk in visual.transformer.resblocks[8:12]:
                # Attach LoRA to MLP c_fc/c_proj (nn.MultiheadAttention accesses out_proj.weight directly).
                blk.mlp.c_fc = LoRALinear(blk.mlp.c_fc, r=4, alpha=8.0, drop=0.1)
                blk.mlp.c_proj = LoRALinear(blk.mlp.c_proj, r=4, alpha=8.0, drop=0.1)
                for p in (blk.mlp.c_fc.A, blk.mlp.c_fc.B, blk.mlp.c_proj.A, blk.mlp.c_proj.B):
                    enc_params.append(p)
        elif mode == "unfreeze_last2":
            for blk in visual.transformer.resblocks[10:12]:
                for p in blk.parameters():
                    p.requires_grad = True
                    enc_params.append(p)
            for p in visual.ln_post.parameters():
                p.requires_grad = True
                enc_params.append(p)
            if isinstance(visual.proj, nn.Parameter):
                visual.proj.requires_grad = True
                enc_params.append(visual.proj)
        else:
            raise ValueError(mode)

        clf_net = ClipClassifier(visual, clf.coef_, clf.intercept_, cls_names).to(device)
        n_enc = sum(p.numel() for p in enc_params)
        n_head = sum(p.numel() for p in clf_net.head.parameters())
        print(f"\n=== P2.4 RUN: {mode} (trainable enc={n_enc:,}, head={n_head:,}) ===", flush=True)

        opt = torch.optim.AdamW([
            {"params": enc_params, "lr": enc_lr, "weight_decay": 1e-2},
            {"params": list(clf_net.head.parameters()), "lr": head_lr, "weight_decay": 1e-2},
        ])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        crit = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.03)

        # Evaluate epoch 0 (LP-FT init baseline)
        _, va_f0, va_p0 = infer(clf_net, va_ld, device)
        va_pred0 = apply_policy(va_p0, va_f0, LABELS, text_matrix, [q10[r["path"]] for r in val_rows], margin=0.0)
        m0 = eval_metrics(y_val, va_pred0)
        best_key = (m0["macro_recall_5cls"] - 0.5 * m0["unsupported_fp_rate"], m0["macro_f1_5cls"])
        best_state = {k: v.detach().cpu().clone() for k, v in clf_net.state_dict().items()}
        best_ep = 0
        print(f"  ep=00 (init) val_R={m0['macro_recall_5cls']*100:5.1f}% F1={m0['macro_f1_5cls']*100:5.1f}% sup={m0['supported_correct']} FP={m0['unsupported_false_pos']}", flush=True)

        hist = [["ep0", 0, 0.0, m0["macro_recall_5cls"], m0["macro_f1_5cls"], m0["supported_acc"], m0["unsupported_fp_rate"]]]
        bad = 0
        for ep in range(1, epochs + 1):
            clf_net.train()
            tot_l, tot_w = 0.0, 0.0
            for x, y, w in tr_ld:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                w = w.to(device, non_blocking=True, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = clf_net(x)
                    loss = (crit(logits, y) * w).sum() / (w.sum() + 1e-8)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(enc_params + list(clf_net.head.parameters()), 1.0)
                scaler.step(opt)
                scaler.update()
                tot_l += float(loss.item()) * float(w.sum().item())
                tot_w += float(w.sum().item())
            sch.step()
            _, va_f, va_p = infer(clf_net, va_ld, device)
            vp = apply_policy(va_p, va_f, LABELS, text_matrix, [q10[r["path"]] for r in val_rows], margin=0.0)
            mv = eval_metrics(y_val, vp)
            key = (mv["macro_recall_5cls"] - 0.5 * mv["unsupported_fp_rate"], mv["macro_f1_5cls"])
            tl = round(tot_l / max(1e-8, tot_w), 4)
            hist.append([mode, ep, tl, mv["macro_recall_5cls"], mv["macro_f1_5cls"], mv["supported_acc"], mv["unsupported_fp_rate"]])
            improved = key > best_key
            if improved:
                best_key = key
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in clf_net.state_dict().items()}
                bad = 0
            else:
                bad += 1
            print(f"  ep={ep:02d} loss={tl:.3f} val_R={mv['macro_recall_5cls']*100:5.1f}% F1={mv['macro_f1_5cls']*100:5.1f}% sup={mv['supported_correct']} FP={mv['unsupported_false_pos']}{' *BEST*' if improved else ''}", flush=True)
            if bad >= 4:
                print(f"  early stop at ep={ep}", flush=True)
                break

        clf_net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save({"mode": mode, "best_ep": best_ep, "labels": LABELS, "state_dict": best_state}, lora_dir / f"{mode}_best.pt")

        _, va_f, va_p = infer(clf_net, va_ld, device)
        _, te_f, te_p = infer(clf_net, te_ld, device)
        _, ka_f, ka_p = infer(clf_net, ka_ld, device)
        res = {"best_epoch": best_ep, "trainable_enc": n_enc, "history": hist, "configs": {}}
        eval_probs(f"{mode}_m0", {"validation": va_p, "pilot_test": te_p, "kaggle_phone": ka_p},
                   {"validation": va_f, "pilot_test": te_f, "kaggle_phone": ka_f}, LABELS, 0.0, res["configs"])
        eval_probs(f"{mode}_m0.15", {"validation": va_p, "pilot_test": te_p, "kaggle_phone": ka_p},
                   {"validation": va_f, "pilot_test": te_f, "kaggle_phone": ka_f}, LABELS, 0.15, res["configs"])

        write_confusion(lora_dir / f"{mode}_pilot_test_confusion_m0.15.csv", res["configs"][f"{mode}_m0.15"]["pilot_test"]["confusion_matrix"])
        write_confusion(lora_dir / f"{mode}_kaggle_confusion_m0.15.csv", res["configs"][f"{mode}_m0.15"]["kaggle_phone"]["confusion_matrix"])
        del clf_net, visual
        torch.cuda.empty_cache()
        return res

    r_lora = run_lpft("lora_last4", epochs=10, enc_lr=5e-5, head_lr=1e-4)
    r_unf = run_lpft("unfreeze_last2", epochs=8, enc_lr=5e-6, head_lr=5e-5)

    # Measure warm CPU latency of fp32 ViT visual encoder (for Phase 3 comparison vs ONNX int8 190ms)
    full_out = {
        "fp32_parity": fp32_results["parity_fp32_vs_onnx_int8"],
        "lora_last4": r_lora,
        "unfreeze_last2": r_unf,
        "runtime_s": round(time.time() - t0, 1),
    }
    (lora_dir / "metrics.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nDONE P2.4 in {time.time()-t0:.1f}s -> {lora_dir}", flush=True)


if __name__ == "__main__":
    main()
