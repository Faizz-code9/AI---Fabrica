"""P2.1 Baseline snapshot + latency, and P2.2 Frozen FashionCLIP v3 head control.
Writes strictly under phase2/. Never modifies server.py, experiment/, or phase1/.
"""
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fashionclip import image_vector  # noqa: E402
from screening import ACTIVE, NEGATIVE, build, quality, rank, studio_rank  # noqa: E402

OUT = ROOT / "phase2"
LABELS = ["Denim", "Lace", "Satin", "Velvet", "Other"]
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_kaggle():
    manifest = json.loads((ROOT / "phone_test/kaggle/manifest.json").read_text(encoding="utf-8"))
    rows = []
    seen = set()
    for ref in manifest:
        src_lbl = ref.split("/")[1]
        p = ROOT / "phone_test/kaggle" / f"{src_lbl}_{Path(ref).name}"
        if not p.exists():
            continue
        h = sha256(p)
        if h in seen:
            continue
        seen.add(h)
        rows.append({
            "path": p.relative_to(ROOT).as_posix(),
            "label": "Denim" if src_lbl == "denim" else "Other",
            "source_label": src_lbl,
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


def eval_predictions(y_true, y_pred, label_order=LABELS):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    supported = y_true != "Other"
    unsupported = ~supported
    sup_correct = int(np.sum((y_pred == y_true) & supported))
    sup_total = int(np.sum(supported))
    unsup_fp = int(np.sum((y_pred != "Other") & unsupported))
    unsup_total = int(np.sum(unsupported))
    shown = y_pred != "Other"
    shown_correct = int(np.sum((y_pred == y_true) & shown))
    cm = confusion_matrix(y_true, y_pred, labels=label_order)
    per_class = {}
    rep = classification_report(y_true, y_pred, labels=label_order, output_dict=True, zero_division=0)
    for lbl in label_order:
        per_class[lbl] = {
            "precision": round(rep[lbl]["precision"], 4),
            "recall": round(rep[lbl]["recall"], 4),
            "f1": round(rep[lbl]["f1-score"], 4),
            "support": int(rep[lbl]["support"]),
        }
    return {
        "n": int(len(y_true)),
        "macro_recall_5cls": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1_5cls": round(float(f1_score(y_true, y_pred, labels=label_order, average="macro", zero_division=0)), 4),
        "supported_correct": f"{sup_correct}/{sup_total}",
        "supported_acc": round(sup_correct / max(1, sup_total), 4),
        "unsupported_false_pos": f"{unsup_fp}/{unsup_total}",
        "unsupported_fp_rate": round(unsup_fp / max(1, unsup_total), 4),
        "suggestion_rate": round(float(np.sum(shown)) / max(1, len(y_true)), 4),
        "shown_precision": round(shown_correct / max(1, int(np.sum(shown))), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def write_confusion(path: Path, cm, label_order=LABELS):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["actual\\pred", *label_order])
        for lbl, row in zip(label_order, cm):
            w.writerow([lbl, *row])


def write_preds(path: Path, rows, raw_pred, gated_pred, probs, q_warns):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "actual", "raw_pred", "gated_pred", "max_score", "quality_warning"])
        for r, rp, gp, sc, qw in zip(rows, raw_pred, gated_pred, probs, q_warns):
            w.writerow([r["path"], r["label"], rp, gp, f"{sc:.4f}", qw])


def measure_rss_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return -1.0


def main():
    t0 = time.time()
    feat_dir = OUT / "features"
    base_dir = OUT / "baseline"
    v3_dir = OUT / "clip_head_v3"
    for d in (feat_dir, base_dir, v3_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_rows = load_csv(ROOT / "phase1/train.csv")
    val_rows = load_csv(ROOT / "phase1/validation.csv")
    test_rows = load_csv(ROOT / "phase1/pilot_test.csv")
    kaggle_rows = load_kaggle()
    all_rows = train_rows + val_rows + test_rows + kaggle_rows

    print(f"Split sizes: train={len(train_rows)}, val={len(val_rows)}, pilot_test={len(test_rows)}, kaggle={len(kaggle_rows)}", flush=True)

    # Cache frozen FashionCLIP embeddings once.
    cache_path = feat_dir / "clip_v3.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        vec_map = {str(p): v for p, v in zip(data["paths"], data["vectors"])}
        print(f"Loaded {len(vec_map)} cached CLIP vectors.", flush=True)
    else:
        vec_map = {}

    missing = [r["path"] for r in all_rows if r["path"] not in vec_map]
    if missing:
        print(f"Extracting {len(missing)} FashionCLIP vectors...", flush=True)
        for i, rel in enumerate(missing, 1):
            vec_map[rel] = image_vector(ROOT / rel).astype(np.float32)
            if i % 100 == 0 or i == len(missing):
                print(f"  {i}/{len(missing)}", flush=True)
        paths_arr = np.array(sorted(vec_map.keys()))
        vecs_arr = np.stack([vec_map[str(p)] for p in paths_arr])
        np.savez_compressed(cache_path, paths=paths_arr, vectors=vecs_arr)

    text_matrix = build(ACTIVE)

    # Precompute quality warnings for dark thresholds.
    q18_map = {r["path"]: dark_quality(ROOT / r["path"], 18.0) for r in val_rows + test_rows + kaggle_rows}
    q10_map = {r["path"]: dark_quality(ROOT / r["path"], 10.0) for r in val_rows + test_rows + kaggle_rows}
    q0_map = {r["path"]: dark_quality(ROOT / r["path"], 0.0) for r in val_rows + test_rows + kaggle_rows}

    # --- P2.1: Snapshot live baseline + CPU latency & RAM ---
    head_path = ROOT / "experiment/clip_head.npz"
    live_head = np.load(head_path, allow_pickle=False)
    live_labels = [str(x) for x in live_head["labels"]]
    live_w, live_b = live_head["weights"], live_head["bias"]

    # Snapshot read-only copy of active head weights into phase2/baseline/
    shutil.copy2(head_path, base_dir / "active_clip_head.npz")

    sample_paths = [ROOT / r["path"] for r in val_rows[:30]]
    # Warmup
    _ = studio_rank(image_vector(sample_paths[0]), ACTIVE, text_matrix)
    lat_ms = []
    for p in sample_paths:
        s = time.perf_counter()
        v = image_vector(p)
        _ = studio_rank(v, ACTIVE, text_matrix)
        lat_ms.append((time.perf_counter() - s) * 1000.0)
    rss_mb = measure_rss_mb()

    import numpy as _np, onnxruntime as _ort, PIL as _pil, sklearn as _sk
    snap = {
        "timestamp": "2026-12-24",
        "phase1_manifest_sha256": (ROOT / "phase1/manifest.sha256").read_text().split()[0],
        "active_head_sha256": sha256(head_path),
        "vision_onnx_sha256": sha256(ROOT / "marqo/vision_model_quantized.onnx"),
        "text_onnx_sha256": sha256(ROOT / "marqo/text_model_quantized.onnx"),
        "active_labels": ACTIVE,
        "head_label_order": live_labels,
        "negative_prompts": NEGATIVE,
        "quality_thresholds": {"min_side": 150, "dark_mean": 18, "bright_mean": 242, "min_lap_var": 4},
        "preprocessing": "ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'), (224,224), BICUBIC) CLIP norm",
        "versions": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": _np.__version__, "onnxruntime": _ort.__version__,
            "pillow": _pil.__version__, "sklearn": _sk.__version__,
        },
        "seed": SEED,
        "cpu_latency_ms": {
            "n": len(lat_ms),
            "median": round(float(np.median(lat_ms)), 1),
            "p95": round(float(np.percentile(lat_ms, 95)), 1),
            "mean": round(float(np.mean(lat_ms)), 1),
        },
        "rss_mb_after_warmup": rss_mb,
    }
    (base_dir / "snapshot.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")

    def score_head(rows, w, b, label_names, q_map=None, neg_check=True):
        raw_preds, gated_preds, max_scores, q_warns = [], [], [], []
        for r in rows:
            v = vec_map[r["path"]]
            logits = w @ v + b
            ex = np.exp(logits - logits.max())
            probs = ex / ex.sum()
            best_i = int(np.argmax(logits))
            rp = label_names[best_i]
            raw_preds.append(rp)
            max_scores.append(float(probs[best_i]))
            qw = q_map[r["path"]] if q_map else ""
            q_warns.append(qw)
            if qw:
                gated_preds.append("Other")
                continue
            if neg_check:
                sem = text_matrix @ v
                bi = int(sem.argmax())
                if len(ACTIVE) <= bi < len(ACTIVE) + len(NEGATIVE):
                    gated_preds.append("Other")
                    continue
            gated_preds.append(rp if rp in ACTIVE else "Other")
        return raw_preds, gated_preds, max_scores, q_warns

    base_metrics = {}
    for split_name, rows in [("validation", val_rows), ("pilot_test", test_rows), ("kaggle_phone", kaggle_rows)]:
        rp, gp, sc, qw = score_head(rows, live_w, live_b, live_labels, q18_map, neg_check=True)
        _, gp10, _, _ = score_head(rows, live_w, live_b, live_labels, q10_map, neg_check=True)
        _, gp0, _, _ = score_head(rows, live_w, live_b, live_labels, q0_map, neg_check=True)
        y = [r["label"] for r in rows]
        base_metrics[split_name] = {
            "raw": eval_predictions(y, rp),
            "gated_q18": eval_predictions(y, gp),
            "gated_q10": eval_predictions(y, gp10),
            "gated_q0": eval_predictions(y, gp0),
        }
        write_preds(base_dir / f"{split_name}_preds.csv", rows, rp, gp, sc, qw)
        write_confusion(base_dir / f"{split_name}_confusion_gated.csv", base_metrics[split_name]["gated_q18"]["confusion_matrix"])
    (base_dir / "metrics.json").write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")

    # --- P2.2: Train frozen FashionCLIP linear head on Phase 1 v3 with train_weight ---
    X_tr = np.stack([vec_map[r["path"]] for r in train_rows])
    y_tr = np.array([r["label"] for r in train_rows])
    g_tr = np.array([r["group"] for r in train_rows])
    w_tr = np.array([float(r["train_weight"]) for r in train_rows])

    # Select C strictly via 4-fold StratifiedGroupKFold on train ONLY.
    cv_results = {}
    best_c, best_cv = None, -1.0
    skf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    for C in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        oof = np.empty_like(y_tr)
        for tr_i, va_i in skf.split(X_tr, y_tr, g_tr):
            clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
            clf.fit(X_tr[tr_i], y_tr[tr_i], sample_weight=w_tr[tr_i])
            oof[va_i] = clf.predict(X_tr[va_i])
        score = float(balanced_accuracy_score(y_tr, oof))
        cv_results[str(C)] = round(score, 4)
        if score > best_cv:
            best_cv, best_c = score, C

    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED)
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    cls_names = [str(c) for c in clf.classes_]
    np.savez(v3_dir / "model.npz", labels=clf.classes_, weights=clf.coef_, bias=clf.intercept_)

    v3_metrics = {"cv_macro_recall_by_C": cv_results, "best_C": best_c, "best_cv_macro_recall": round(best_cv, 4)}
    # Threshold tuning on validation (prob >= tau for supported class, else Other)
    X_val = np.stack([vec_map[r["path"]] for r in val_rows])
    y_val = np.array([r["label"] for r in val_rows])
    for split_name, rows in [("validation", val_rows), ("pilot_test", test_rows), ("kaggle_phone", kaggle_rows)]:
        rp, gp, sc, qw = score_head(rows, clf.coef_, clf.intercept_, cls_names, q18_map, neg_check=True)
        _, gp10, _, _ = score_head(rows, clf.coef_, clf.intercept_, cls_names, q10_map, neg_check=True)
        _, gp0, _, _ = score_head(rows, clf.coef_, clf.intercept_, cls_names, q0_map, neg_check=True)
        y = [r["label"] for r in rows]
        v3_metrics[split_name] = {
            "raw": eval_predictions(y, rp),
            "gated_q18": eval_predictions(y, gp),
            "gated_q10": eval_predictions(y, gp10),
            "gated_q0": eval_predictions(y, gp0),
        }
        write_preds(v3_dir / f"{split_name}_preds.csv", rows, rp, gp, sc, qw)
        write_confusion(v3_dir / f"{split_name}_confusion_gated.csv", v3_metrics[split_name]["gated_q18"]["confusion_matrix"])

    # Also train an unweighted balanced-class control (matches old train_heads.py) for clean ablation.
    clf_uw = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf_uw.fit(X_tr, y_tr)
    uw_names = [str(c) for c in clf_uw.classes_]
    _, gp_uw_val, _, _ = score_head(val_rows, clf_uw.coef_, clf_uw.intercept_, uw_names, q18_map, neg_check=True)
    _, gp_uw_kag, _, _ = score_head(kaggle_rows, clf_uw.coef_, clf_uw.intercept_, uw_names, q18_map, neg_check=True)
    v3_metrics["ablation_unweighted_balanced"] = {
        "validation_gated_q18": eval_predictions([r["label"] for r in val_rows], gp_uw_val),
        "kaggle_phone_gated_q18": eval_predictions([r["label"] for r in kaggle_rows], gp_uw_kag),
    }

    (v3_dir / "config.json").write_text(json.dumps({
        "model": "Frozen Marqo FashionCLIP + LogisticRegression (sample_weight=train_weight)",
        "seed": SEED, "best_C": best_c, "labels": cls_names,
        "manifest_sha256": snap["phase1_manifest_sha256"],
    }, indent=2), encoding="utf-8")
    (v3_dir / "metrics.json").write_text(json.dumps(v3_metrics, indent=2), encoding="utf-8")

    # Compact console summary
    print("\n=== P2.1 BASELINE SNAPSHOT ===")
    print(f"CPU latency: median={snap['cpu_latency_ms']['median']} ms, p95={snap['cpu_latency_ms']['p95']} ms | RSS={rss_mb} MB")
    for name, m in [("Baseline (live)", base_metrics), ("CLIP head v3 (weighted)", v3_metrics)]:
        print(f"\n--- {name} ---")
        for sp in ("validation", "pilot_test", "kaggle_phone"):
            for mode in ("raw", "gated_q18", "gated_q10"):
                d = m[sp][mode]
                print(f"  {sp:12} {mode:10} | sup={d['supported_correct']:>5} ({d['supported_acc']*100:5.1f}%) | unsup_FP={d['unsupported_false_pos']:>5} ({d['unsupported_fp_rate']*100:5.1f}%) | macroR={d['macro_recall_5cls']*100:5.1f}% | macroF1={d['macro_f1_5cls']*100:5.1f}%")
    print(f"\nDone in {time.time()-t0:.1f}s. Best CV C={best_c} ({best_cv*100:.1f}%). CV={cv_results}")


if __name__ == "__main__":
    main()
