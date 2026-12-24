"""Phase 3 diagnostic evaluation of frozen candidate (unfreeze_last2_best.pt, q10, CPU).
Evaluates ONLY read-only held-out/historical diagnostic sets with zero retraining.
Compares apples-to-apples against the live baseline numbers documented in experiment/REPORT.md
and phone_test/*/REPORT.md.
"""
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phase4.fp32_backend import LABELS, StagingModel  # noqa: E402

OUT = ROOT / "phase3"
OUT.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load_holdout_49():
    """Use the actual baseline file list, which also excludes the Lace_05 duplicate."""
    seen, rows = set(), []
    with (ROOT / "experiment/holdout_live.csv").open(encoding="utf-8-sig") as f:
        for record in csv.DictReader(f):
            p = ROOT / "holdout" / record["image"]
            digest = hashlib.sha256(p.read_bytes()).digest()
            if digest in seen:
                raise ValueError(f"Repeated holdout content: {p.name}")
            seen.add(digest)
            rows.append((p, record["tag"]))
    if len(rows) != 49 or sum(label == "Other" for _, label in rows) != 15:
        raise ValueError("Historical baseline cohort changed")
    return rows


def main():
    t0 = time.time()
    model = StagingModel(device="cpu", dark_thresh=10.0, margin=0.0)
    print(f"Loaded unfreeze_last2_best.pt on CPU in {time.time()-t0:.1f}s", flush=True)

    report = {"model": "unfreeze_last2_best.pt (fp32, q10, m=0, CPU)"}

    # 1. Historical FabNet holdout (49 items: 34 supported, 15 unsupported)
    h_rows = load_holdout_49()
    yt, yp, warns, lats = [], [], [], []
    # Warmup
    _ = model.analyze_path(h_rows[0][0])
    for p, lbl in h_rows:
        s = time.perf_counter()
        out = model.analyze_path(p)
        lats.append((time.perf_counter() - s) * 1000.0)
        yt.append(lbl)
        yp.append(out["top"])
        warns.append(out["warning"])
    sup_ok = sum(t == p and t != "Other" for t, p in zip(yt, yp))
    sup_n = sum(t != "Other" for t in yt)
    wh_ok = sum(p == "Other" and t == "Other" for t, p in zip(yt, yp))
    unsup_n = sum(t == "Other" for t in yt)
    fp_n = unsup_n - wh_ok
    cm_h = confusion_matrix(yt, yp, labels=LABELS).tolist()
    rep_h = classification_report(yt, yp, labels=LABELS, output_dict=True, zero_division=0)
    report["holdout_49"] = {
        "predictions": [dict(image=p.name, tag=lbl, first=pred, warning=w)
                        for (p, lbl), pred, w in zip(h_rows, yp, warns)],
        "supported_correct": f"{sup_ok}/{sup_n}", "supported_acc": round(sup_ok / sup_n, 4),
        "supported_ci95": wilson_ci(sup_ok, sup_n),
        "unsupported_withheld": f"{wh_ok}/{unsup_n}", "unsupported_fp": f"{fp_n}/{unsup_n}",
        "unsupported_fp_ci95": wilson_ci(fp_n, unsup_n),
        "macro_f1": round(float(f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)), 4),
        "per_class": {l: {"P": round(rep_h[l]["precision"], 3), "R": round(rep_h[l]["recall"], 3), "n": int(rep_h[l]["support"])} for l in LABELS},
        "confusion_matrix": cm_h,
        "end_to_end_cpu_ms": {"median": round(float(np.median(lats)), 1), "p95": round(float(np.percentile(lats, 95)), 1)},
    }
    print(f"\n[holdout_49] sup={sup_ok}/{sup_n} ({sup_ok/sup_n*100:.1f}%) | withheld={wh_ok}/{unsup_n} (FP={fp_n}/{unsup_n}) | F1={report['holdout_49']['macro_f1']*100:.1f}% | e2e CPU med={report['holdout_49']['end_to_end_cpu_ms']['median']}ms p95={report['holdout_49']['end_to_end_cpu_ms']['p95']}ms", flush=True)
    print("  per_class:", report["holdout_49"]["per_class"])
    print("  cm:", cm_h)

    # 2. DTD texture_check (24 images)
    tc_rows = list(csv.reader((ROOT / "texture_check/sources.csv").open(encoding="utf-8-sig")))
    tc_ct = Counter()
    for name, tag, _ in tc_rows:
        out = model.analyze_path(ROOT / "texture_check" / name)
        tc_ct[(tag, out["top"] if not out["warning"] else f"W:{out['warning']}")] += 1
    report["texture_check_24"] = {f"{k[0]} -> {k[1]}": v for k, v in sorted(tc_ct.items())}
    tc_shown = sum(v for (_, pred), v in tc_ct.items() if not pred.startswith("W:"))
    print(f"\n[texture_check_24] shown={tc_shown}/24 | withheld={24-tc_shown}/24", report["texture_check_24"])

    # 3. Mendeley Spot defect-only phone photos (30 real Samsung phone images)
    m_manifest = json.loads((ROOT / "phone_test/mendeley/manifest.json").read_text(encoding="utf-8"))
    m_ct = Counter()
    for item in m_manifest:
        out = model.analyze_path(ROOT / "phone_test/mendeley" / (item["id"] + ".jpg"))
        m_ct[out["top"] if not out["warning"] else out["warning"]] += 1
    report["mendeley_spot_30"] = dict(m_ct)
    print(f"\n[mendeley_spot_30] {dict(m_ct)}")

    # 4. Parity check on Kaggle phone (44) & pilot_test (60) through the ACTUAL StagingModel class
    ka_manifest = json.loads((ROOT / "phone_test/kaggle/manifest.json").read_text(encoding="utf-8"))
    seen, ka_ct = set(), Counter()
    for ref in ka_manifest:
        lbl = ref.split("/")[1]
        p = ROOT / "phone_test/kaggle" / f"{lbl}_{Path(ref).name}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in seen: continue
        seen.add(h)
        out = model.analyze_path(p)
        ka_ct[(lbl, out["top"])] += 1
    ka_d = ka_ct[("denim", "Denim")]
    ka_fp = sum(v for (src, pred), v in ka_ct.items() if src != "denim" and pred != "Other")
    report["kaggle_phone_parity"] = {"denim_correct": f"{ka_d}/20", "unsupported_fp": f"{ka_fp}/24", "detail": {f"{k[0]}->{k[1]}": v for k, v in sorted(ka_ct.items())}}
    print(f"\n[kaggle_phone_parity] Denim={ka_d}/20 | FP={ka_fp}/24 | {report['kaggle_phone_parity']['detail']}")

    pt_rows = list(csv.DictReader((ROOT / "phase1/pilot_test.csv").open(encoding="utf-8-sig")))
    pt_ok = pt_sup = pt_fp = pt_unsup = 0
    for r in pt_rows:
        out = model.analyze_path(ROOT / r["path"])
        if r["label"] == "Other":
            pt_unsup += 1
            if out["top"] != "Other": pt_fp += 1
        else:
            pt_sup += 1
            if out["top"] == r["label"]: pt_ok += 1
    report["pilot_test_parity"] = {"supported_correct": f"{pt_ok}/{pt_sup}", "unsupported_fp": f"{pt_fp}/{pt_unsup}"}
    print(f"\n[pilot_test_parity] sup={pt_ok}/{pt_sup} | FP={pt_fp}/{pt_unsup}")

    # 5. Non-fabric sanity check (synthetic solid + noise + sklearn images if available)
    nonfab = {}
    try:
        from sklearn.datasets import load_sample_image
        from io import BytesIO
        from PIL import Image
        for sname in ("china.jpg", "flower.jpg"):
            buf = BytesIO()
            Image.fromarray(load_sample_image(sname)).save(buf, format="JPEG")
            out = model.analyze_bytes(buf.getvalue())
            nonfab[sname] = {"top": out["top"], "warning": out["warning"]}
    except Exception as e:
        nonfab["err"] = str(e)
    report["non_fabric_check"] = nonfab
    print(f"\n[non_fabric_check] {nonfab}")

    (OUT / "paired_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT / 'paired_metrics.json'}")


if __name__ == "__main__":
    main()
