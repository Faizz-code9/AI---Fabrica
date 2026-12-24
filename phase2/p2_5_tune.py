"""P2.5 Validation-only threshold & dark-fabric calibration + candidate export + parity check.
Tunes strictly on phase1/validation.csv (plus CV diagnostic on train).
Evaluates pilot_test and kaggle_phone read-only. Never modifies live app files.
"""
import csv
import hashlib
import json
import sys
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
            "group": f"kaggle:{p.stem}",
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


def predict_with_thresholds(vecs, w, b, cls_names, text_matrix, q_warns, tau=0.0, margin=0.0, use_neg=True):
    other_i = cls_names.index("Other")
    preds = []
    for v, qw in zip(vecs, q_warns):
        if qw:
            preds.append("Other")
            continue
        if use_neg:
            sem = text_matrix @ v
            bi = int(sem.argmax())
            if len(ACTIVE) <= bi < len(ACTIVE) + len(NEGATIVE):
                preds.append("Other")
                continue
        logits = w @ v + b
        ex = np.exp(logits - logits.max())
        probs = ex / ex.sum()
        sup_probs = [(probs[i], cls_names[i]) for i in range(len(cls_names)) if cls_names[i] != "Other"]
        sup_probs.sort(reverse=True)
        top_p, top_lbl = sup_probs[0]
        p_other = probs[other_i]
        # Require top supported class to beat Other, meet tau, and beat Other by margin.
        if top_lbl in ACTIVE and top_p >= p_other and top_p >= tau and (top_p - p_other) >= margin:
            preds.append(top_lbl)
        else:
            preds.append("Other")
    return preds


def main():
    cache = np.load(OUT / "features/clip_v3.npz", allow_pickle=False)
    vec_map = {str(p): v for p, v in zip(cache["paths"], cache["vectors"])}
    text_matrix = build(ACTIVE)

    train_rows = load_csv(ROOT / "phase1/train.csv")
    val_rows = load_csv(ROOT / "phase1/validation.csv")
    test_rows = load_csv(ROOT / "phase1/pilot_test.csv")
    kaggle_rows = load_kaggle()

    all_eval = val_rows + test_rows + kaggle_rows
    q_maps = {
        dt: {r["path"]: dark_quality(ROOT / r["path"], dt) for r in all_eval}
        for dt in (18.0, 10.0, 0.0)
    }

    # Check mean luminance of the 6 dark-flagged pilot items
    dark_check = []
    for r in val_rows + test_rows:
        if q_maps[18.0][r["path"]]:
            with Image.open(ROOT / r["path"]) as im:
                g = np.asarray(ImageOps.fit(ImageOps.exif_transpose(im).convert("L"), (224, 224)), dtype=float)
            dark_check.append((r["label"], r["path"], round(float(g.mean()), 1), q_maps[10.0][r["path"]] or "PASS"))
    print("Dark-flagged eval items (q18 -> q10):", dark_check)

    # Load frozen CLIP v3 head (C=30.0) AND live baseline
    v3_npz = np.load(OUT / "clip_head_v3/model.npz", allow_pickle=False)
    v3_names = [str(c) for c in v3_npz["labels"]]
    v3_w, v3_b = v3_npz["weights"], v3_npz["bias"]

    base_npz = np.load(OUT / "baseline/active_clip_head.npz", allow_pickle=False)
    base_names = [str(c) for c in base_npz["labels"]]
    base_w, base_b = base_npz["weights"], base_npz["bias"]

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

    # Sweep (C, tau, margin) using TRAIN OOF + VALIDATION ONLY (never pilot_test or kaggle!)
    print("\n=== P2.5 VALIDATION THRESHOLD SWEEP (CLIP v3 weighted, dark_thresh=10) ===")
    candidates = []
    skf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    for C in (3.0, 10.0, 30.0):
        # Train OOF predictions to avoid picking overly noisy validation-only thresholds
        oof_p = np.zeros((len(train_rows), len(LABELS)), dtype=np.float32)
        clf_full = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr, y_tr, sample_weight=w_tr)
        names = [str(c) for c in clf_full.classes_]
        for tr_i, va_i in skf.split(X_tr, y_tr, g_tr):
            c_fold = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(X_tr[tr_i], y_tr[tr_i], sample_weight=w_tr[tr_i])
            oof_p[va_i] = c_fold.predict_proba(X_tr[va_i])
        other_i = names.index("Other")
        for tau in (0.0, 0.35, 0.45, 0.55, 0.65, 0.75):
            for margin in (0.0, 0.15, 0.30):
                # OOF score (no neg check needed, measures pure calibrated rejection)
                oof_pred = []
                for probs in oof_p:
                    sp = sorted([(probs[i], names[i]) for i in range(len(names)) if names[i] != "Other"], reverse=True)
                    top_p, top_lbl = sp[0]
                    p_o = probs[other_i]
                    oof_pred.append(top_lbl if (top_p >= p_o and top_p >= tau and top_p - p_o >= margin) else "Other")
                m_oof = eval_metrics(y_tr, oof_pred)
                # Validation score with full gating (q10 + negative prompt)
                val_pred = predict_with_thresholds(X_val, clf_full.coef_, clf_full.intercept_, names, text_matrix,
                                                   [q_maps[10.0][r["path"]] for r in val_rows], tau=tau, margin=margin)
                m_val = eval_metrics(y_val, val_pred)
                candidates.append({
                    "C": C, "tau": tau, "margin": margin,
                    "oof_macroR": m_oof["macro_recall_5cls"], "oof_sup_acc": m_oof["supported_acc"], "oof_fp": m_oof["unsupported_fp_rate"],
                    "val_macroR": m_val["macro_recall_5cls"], "val_sup_acc": m_val["supported_acc"], "val_fp": m_val["unsupported_fp_rate"],
                    "val_sup_str": m_val["supported_correct"], "val_fp_str": m_val["unsupported_false_pos"],
                    "val_macroF1": m_val["macro_f1_5cls"],
                })

    # Show Pareto-interesting operating points: balanced vs. low-FP (<= 11.1% on val, <= 1/9)
    print("\nTop 8 by val_macroR (strictly val + OOF):")
    for c in sorted(candidates, key=lambda x: (x["val_macroR"], x["oof_macroR"], -x["val_fp"]), reverse=True)[:8]:
        print(f"  C={c['C']:4} tau={c['tau']:.2f} m={c['margin']:.2f} | OOF R={c['oof_macroR']*100:5.1f}% FP={c['oof_fp']*100:5.1f}% | VAL R={c['val_macroR']*100:5.1f}% F1={c['val_macroF1']*100:5.1f}% sup={c['val_sup_str']} FP={c['val_fp_str']}")

    print("\nTop 8 low-FP operating points (val_fp <= 0.12 and oof_fp <= 0.15):")
    low_fp = [c for c in candidates if c["val_fp"] <= 0.12 and c["oof_fp"] <= 0.15]
    for c in sorted(low_fp, key=lambda x: (x["val_sup_acc"], x["oof_macroR"], x["val_macroR"]), reverse=True)[:8]:
        print(f"  C={c['C']:4} tau={c['tau']:.2f} m={c['margin']:.2f} | OOF R={c['oof_macroR']*100:5.1f}% FP={c['oof_fp']*100:5.1f}% | VAL R={c['val_macroR']*100:5.1f}% F1={c['val_macroF1']*100:5.1f}% sup={c['val_sup_str']} FP={c['val_fp_str']}")

    # Pick balanced winner STRICTLY using OOF + val (no test/kaggle peeking!)
    # Rule: maximize (0.5 * oof_macroR + 0.5 * val_macroR) subject to oof_fp <= 0.15 and val_fp <= 0.25
    eligible = [c for c in candidates if c["oof_fp"] <= 0.15 and c["val_fp"] <= 0.25]
    if not eligible:
        eligible = candidates
    winner = max(eligible, key=lambda x: (0.5 * x["oof_macroR"] + 0.5 * x["val_macroR"], -x["oof_fp"], -x["val_fp"]))
    # Also pick a conservative low-FP candidate (val_fp <= 0.12, oof_fp <= 0.12)
    cons_pool = [c for c in candidates if c["oof_fp"] <= 0.12 and c["val_fp"] <= 0.12]
    conservative = max(cons_pool, key=lambda x: (0.5 * x["oof_macroR"] + 0.5 * x["val_macroR"], x["val_sup_acc"])) if cons_pool else winner

    # Refit winner and conservative cleanly, evaluate ONCE on locked pilot_test & kaggle_phone
    def evaluate_cfg(cfg, tag):
        clf = LogisticRegression(C=cfg["C"], max_iter=1000, random_state=SEED).fit(X_tr, y_tr, sample_weight=w_tr)
        names = [str(c) for c in clf.classes_]
        out = {"config": cfg}
        for sp_name, X_s, y_s, rows_s in [
            ("validation", X_val, y_val, val_rows),
            ("pilot_test", X_test, y_test, test_rows),
            ("kaggle_phone", X_kag, y_kag, kaggle_rows),
        ]:
            out[sp_name] = {}
            for dt in (18.0, 10.0):
                preds = predict_with_thresholds(
                    X_s, clf.coef_, clf.intercept_, names, text_matrix,
                    [q_maps[dt][r["path"]] for r in rows_s],
                    tau=cfg["tau"], margin=cfg["margin"], use_neg=True
                )
                out[sp_name][f"q{int(dt)}"] = eval_metrics(y_s, preds)
        print(f"\n=== FINAL LOCKED EVAL: {tag} (C={cfg['C']}, tau={cfg['tau']}, margin={cfg['margin']}) ===")
        for sp_name in ("validation", "pilot_test", "kaggle_phone"):
            for k in ("q18", "q10"):
                d = out[sp_name][k]
                print(f"  {sp_name:12} {k} | sup={d['supported_correct']:>5} ({d['supported_acc']*100:5.1f}%) | unsup_FP={d['unsupported_false_pos']:>5} ({d['unsupported_fp_rate']*100:5.1f}%) | prec={d['shown_precision']*100:5.1f}% | macroR={d['macro_recall_5cls']*100:5.1f}% | macroF1={d['macro_f1_5cls']*100:5.1f}%")
        # Show per-class recall on pilot_test (q10)
        print("  pilot_test q10 per-class:", {l: f"P={v['precision']:.2f} R={v['recall']:.2f} (n={v['support']})" for l, v in out["pilot_test"]["q10"]["per_class"].items()})
        return clf, names, out

    w_clf, w_names, w_res = evaluate_cfg(winner, "BALANCED_CANDIDATE")
    c_clf, c_names, c_res = evaluate_cfg(conservative, "CONSERVATIVE_LOW_FP")

    # Also test baseline with dark_thresh=10 vs 18 and analyze Satin FPs
    print("\n=== SATIN FALSE-POSITIVE CHECK ON pilot_test (q10) ===")
    for label, w, b, names, tau, margin in [
        ("baseline_live", base_w, base_b, base_names, 0.0, 0.0),
        ("clip_v3_default", v3_w, v3_b, v3_names, 0.0, 0.0),
        ("clip_v3_balanced", w_clf.coef_, w_clf.intercept_, w_names, winner["tau"], winner["margin"]),
        ("clip_v3_conservative", c_clf.coef_, c_clf.intercept_, c_names, conservative["tau"], conservative["margin"]),
    ]:
        preds = predict_with_thresholds(X_test, w, b, names, text_matrix, [q_maps[10.0][r["path"]] for r in test_rows], tau=tau, margin=margin)
        fps = [(r["path"], r["label"], p) for r, p in zip(test_rows, preds) if r["label"] == "Other" and p != "Other"]
        print(f"  {label:22}: {len(fps)} FPs -> {fps}")

    # Export selected balanced candidate to separate path (never overwriting experiment/clip_head.npz!)
    sel_dir = OUT / "selected_candidate"
    sel_dir.mkdir(parents=True, exist_ok=True)
    np.savez(sel_dir / "clip_head_v3_balanced.npz", labels=w_clf.classes_, weights=w_clf.coef_, bias=w_clf.intercept_)
    np.savez(sel_dir / "clip_head_v3_conservative.npz", labels=c_clf.classes_, weights=c_clf.coef_, bias=c_clf.intercept_)

    # Output parity check: verify saved .npz reproduces exact same predictions on 10 pilot_test images
    reloaded = np.load(sel_dir / "clip_head_v3_balanced.npz", allow_pickle=False)
    r_names = [str(x) for x in reloaded["labels"]]
    p_mem = predict_with_thresholds(X_test[:10], w_clf.coef_, w_clf.intercept_, w_names, text_matrix, [q_maps[10.0][r["path"]] for r in test_rows[:10]], tau=winner["tau"], margin=winner["margin"])
    p_disk = predict_with_thresholds(X_test[:10], reloaded["weights"], reloaded["bias"], r_names, text_matrix, [q_maps[10.0][r["path"]] for r in test_rows[:10]], tau=winner["tau"], margin=winner["margin"])
    assert p_mem == p_disk, "Export parity check FAILED!"

    # Also verify live raw image_vector parity on 3 sample files
    live_parity = []
    for r in test_rows[:3]:
        v_live = image_vector(ROOT / r["path"])
        cos = float(np.dot(v_live, vec_map[r["path"]]))
        live_parity.append((r["path"], round(cos, 6)))
    print("\nExport parity check PASSED (mem == disk). Live embedding cosine parity:", live_parity)

    # Save confusion matrix and metadata
    with (sel_dir / "balanced_pilot_test_confusion_q10.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["actual\\pred", *LABELS])
        for lbl, row in zip(LABELS, w_res["pilot_test"]["q10"]["confusion_matrix"]):
            w.writerow([lbl, *row])

    with (sel_dir / "conservative_pilot_test_confusion_q10.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["actual\\pred", *LABELS])
        for lbl, row in zip(LABELS, c_res["pilot_test"]["q10"]["confusion_matrix"]):
            w.writerow([lbl, *row])

    summary = {
        "dark_flagged_eval": dark_check,
        "sweep_count": len(candidates),
        "balanced_candidate": w_res,
        "conservative_candidate": c_res,
        "live_embedding_cosine_parity": live_parity,
        "all_sweep": candidates,
    }
    (sel_dir / "tuning_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved report and candidate weights to {sel_dir}")


if __name__ == "__main__":
    main()
