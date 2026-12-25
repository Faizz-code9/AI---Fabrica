"""Apples-to-apples test of Phase 1 v4 (matched TC7 Other field negatives) on frozen Marqo FashionCLIP.
Reuses phase2/features/clip_v3.npz cache and extracts only new tc7_other embeddings into clip_v4.npz.
Never touches live app, experiment/, validation split, or pilot_test split.
"""
import csv
import hashlib
import json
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
from screening import ACTIVE, NEGATIVE, build  # noqa: E402

OUT = ROOT / "phase2"
LABELS = ["Denim", "Lace", "Satin", "Velvet", "Other"]
SEED = 42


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
        "unsupported_false_pos": f"{fp}/{ut}",
        "unsupported_fp_rate": round(fp / max(1, ut), 4),
        "suggestion_rate": round(float(np.sum(shown)) / max(1, len(yt)), 4),
        "shown_precision": round(shown_ok / max(1, int(np.sum(shown))), 4),
        "per_class": {l: {"precision": round(rep[l]["precision"], 4), "recall": round(rep[l]["recall"], 4), "f1": round(rep[l]["f1-score"], 4), "support": int(rep[l]["support"])} for l in LABELS},
        "confusion_matrix": confusion_matrix(yt, yp, labels=LABELS).tolist(),
    }


def predict_rows(vecs, w, b, names, text_matrix, q_warns, tau=0.0, margin=0.0):
    other_i = names.index("Other")
    preds = []
    for v, qw in zip(vecs, q_warns):
        if qw:
            preds.append("Other")
            continue
        sem = text_matrix @ v
        bi = int(sem.argmax())
        if len(ACTIVE) <= bi < len(ACTIVE) + len(NEGATIVE):
            preds.append("Other")
            continue
        logits = w @ v + b
        ex = np.exp(logits - logits.max())
        probs = ex / ex.sum()
        sp = sorted([(probs[i], names[i]) for i in range(len(names)) if names[i] != "Other"], reverse=True)
        top_p, top_lbl = sp[0]
        p_o = probs[other_i]
        preds.append(top_lbl if (top_lbl in ACTIVE and top_p >= p_o and top_p >= tau and top_p - p_o >= margin) else "Other")
    return preds


def main():
    t0 = time.time()
    v4_dir = OUT / "clip_head_v4"
    v4_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_csv(ROOT / "phase1/train.csv")
    val_rows = load_csv(ROOT / "phase1/validation.csv")
    test_rows = load_csv(ROOT / "phase1/pilot_test.csv")
    kaggle_rows = load_kaggle()

    # Load existing v3 cache and add new tc7_other vectors
    c4_path = OUT / "features/clip_v4.npz"
    src_cache = c4_path if c4_path.exists() else (OUT / "features/clip_v3.npz")
    data = np.load(src_cache, allow_pickle=False)
    vec_map = {str(p): v for p, v in zip(data["paths"], data["vectors"])}
    missing = [r["path"] for r in train_rows + val_rows + test_rows + kaggle_rows if r["path"] not in vec_map]
    if missing:
        print(f"Extracting {len(missing)} new FashionCLIP vectors...", flush=True)
        for i, rel in enumerate(missing, 1):
            vec_map[rel] = image_vector(ROOT / rel).astype(np.float32)
            if i % 50 == 0 or i == len(missing):
                print(f"  {i}/{len(missing)}", flush=True)
        paths_arr = np.array(sorted(vec_map.keys()))
        vecs_arr = np.stack([vec_map[str(p)] for p in paths_arr])
        np.savez_compressed(c4_path, paths=paths_arr, vectors=vecs_arr)

    text_matrix = build(ACTIVE)
    q10 = {r["path"]: dark_quality(ROOT / r["path"], 10.0) for r in val_rows + test_rows + kaggle_rows}
    q18 = {r["path"]: dark_quality(ROOT / r["path"], 18.0) for r in val_rows + test_rows + kaggle_rows}

    X_tr = np.stack([vec_map[r["path"]] for r in train_rows])
    y_tr = np.array([r["label"] for r in train_rows])
    g_tr = np.array([r["group"] for r in train_rows])
    w_tr = np.array([float(r["train_weight"]) for r in train_rows])

    X_val = np.stack([vec_map[r["path"]] for r in val_rows])
    y_val = [r["label"] for r in val_rows]
    X_test = np.stack([vec_map[r["path"]] for r in test_rows])
    y_test = [r["label"] for r in test_rows]
    X_kag = np.stack([vec_map[r["path"]] for r in kaggle_rows])
    y_kag = [r["label"] for r in kaggle_rows]

    skf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    cv_scores = {}
    best_c, best_cv = None, -1.0
    for C in (1.0, 3.0, 10.0, 30.0):
        oof = np.empty_like(y_tr)
        for tr_i, va_i in skf.split(X_tr, y_tr, g_tr):
            clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
            clf.fit(X_tr[tr_i], y_tr[tr_i], sample_weight=w_tr[tr_i])
            oof[va_i] = clf.predict(X_tr[va_i])
        sc = float(balanced_accuracy_score(y_tr, oof))
        cv_scores[str(C)] = round(sc, 4)
        if sc > best_cv:
            best_cv, best_c = sc, C

    print(f"Train CV (v4, n={len(train_rows)}): {cv_scores} -> best_C={best_c}")

    results = {"cv_macro_recall": cv_scores, "best_C": best_c, "configs": {}}
    # Compare both argmax (m=0) and margin m=0.15 / m=0.30 across C=10,30 AND unweighted balanced ablation
    for label, C, weighted, margin in [
        ("v4_weighted_C30_m0", 30.0, True, 0.0),
        ("v4_weighted_C10_m0", 10.0, True, 0.0),
        ("v4_weighted_C30_m0.15", 30.0, True, 0.15),
        ("v4_weighted_C10_m0.15", 10.0, True, 0.15),
        ("v4_unweighted_bal_C10_m0", 10.0, False, 0.0),
        ("v4_unweighted_bal_C30_m0", 30.0, False, 0.0),
    ]:
        if weighted:
            clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr, y_tr, sample_weight=w_tr)
        else:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=SEED).fit(X_tr, y_tr)
        names = [str(c) for c in clf.classes_]
        entry = {}
        for sp_name, X_s, y_s, r_s in [("validation", X_val, y_val, val_rows), ("pilot_test", X_test, y_test, test_rows), ("kaggle_phone", X_kag, y_kag, kaggle_rows)]:
            preds10 = predict_rows(X_s, clf.coef_, clf.intercept_, names, text_matrix, [q10[r["path"]] for r in r_s], margin=margin)
            entry[sp_name] = eval_metrics(y_s, preds10)
            if sp_name == "kaggle_phone":
                ct = Counter((r["source_label"], p) for r, p in zip(r_s, preds10))
                entry["kaggle_breakdown"] = {src: {p: ct[(src, p)] for _, p in sorted(ct) if _ == src} for src in sorted({k[0] for k in ct})}
        results["configs"][label] = entry
        print(f"\n[{label}] (q10)")
        for sp_name in ("validation", "pilot_test", "kaggle_phone"):
            d = entry[sp_name]
            print(f"  {sp_name:12} | sup={d['supported_correct']:>5} ({d['supported_acc']*100:5.1f}%) | unsup_FP={d['unsupported_false_pos']:>5} ({d['unsupported_fp_rate']*100:5.1f}%) | prec={d['shown_precision']*100:5.1f}% | macroR={d['macro_recall_5cls']*100:5.1f}% | macroF1={d['macro_f1_5cls']*100:5.1f}%")
        print("  kaggle breakdown:", entry["kaggle_breakdown"])

        if label == "v4_weighted_C30_m0":
            np.savez(v4_dir / "model_C30_weighted.npz", labels=clf.classes_, weights=clf.coef_, bias=clf.intercept_)
        if label == "v4_unweighted_bal_C30_m0":
            np.savez(v4_dir / "model_C30_balanced.npz", labels=clf.classes_, weights=clf.coef_, bias=clf.intercept_)

    (v4_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s. Saved to {v4_dir}")


if __name__ == "__main__":
    main()
