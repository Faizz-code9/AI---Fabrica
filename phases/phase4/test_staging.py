"""Isolated Phase 4 live-HTTP verification for phase4/staging_server.py.
Spawns uvicorn in a subprocess with a temporary staging directory, runs end-to-end checks
via requests (no httpx needed), and tears down cleanly. Zero impact on live port 8765.
"""
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    PORT = sock.getsockname()[1]
BASE = f"http://127.0.0.1:{PORT}"
SAMPLES = {"Denim": "Denim_01", "Satin": "Satin_09", "Velvet": "Velvet_00", "Lace": "Lace_00"}

with tempfile.TemporaryDirectory() as tmp:
    env = os.environ.copy()
    (Path(tmp)/"live").mkdir()
    env.update(LOCALAPPDATA=str(Path(tmp)/"live"), LOOP_STAGE_DIR=tmp,
               LOOP_STAGE_PORT=str(PORT), HF_HUB_OFFLINE="1")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(ROOT / "phases/phase4/staging_server.py")],
        cwd=str(ROOT), env=env,
    )
    try:
        # Wait for /health
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("Staging exited during startup")
            try:
                r = requests.get(f"{BASE}/health", timeout=2)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Staging server startup timed out")

        assert r.headers.get("x-model-version") == "unfreeze_last2_fp32_q10", r.headers
        assert r.headers.get("x-frame-options") == "DENY"
        assert (Path(tmp)/"TextileLoopAI/accounts.sqlite3").exists()
        assert not (Path(tmp)/"live/TextileLoopAI/accounts.sqlite3").exists()
        print("PASS health + headers:", r.json())

        s = requests.Session()
        s.headers["Origin"] = BASE

        # Auth guards
        assert s.post(f"{BASE}/scan", data=b"123").status_code == 401
        assert s.get(f"{BASE}/projects").status_code == 401
        print("PASS auth required on /scan and /projects")

        # Origin CSRF guard
        assert requests.post(f"{BASE}/register", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
        print("PASS CSRF origin guard (403)")

        # Register isolated test user
        r = s.post(f"{BASE}/register", json={"name": "Stage Tester", "email": "stage@example.com", "password": "StrongStagingPassword123"})
        assert r.status_code == 200, r.text
        print("PASS register isolated user:", r.json())
        assert set(s.cookies.keys()) == {"loop_staging_session"}

        # Catalog check (50 project guides)
        projs = s.get(f"{BASE}/projects").json()
        assert len(projs) == 50, len(projs)
        print("PASS catalog intact: 50 projects")

        # All 4 studio sample swatches
        for expected, fname in SAMPLES.items():
            raw = (ROOT / "datasets/visual_pilot" / f"{fname}.jpg").read_bytes()
            r = s.post(f"{BASE}/scan", data=raw, timeout=90)
            assert r.status_code == 200, r.text
            d = r.json()
            print(f"  /sample/{expected:6} -> {d}")
            assert d["matches"] and d["matches"][0] == expected and not d["warning"], d
        print("PASS all 4 studio sample swatches recognized at rank 1")

        # Dark Velvet q10 rescue
        dark_raw = (ROOT / "datasets/visual_pilot/Velvet_10.jpg").read_bytes()
        r = s.post(f"{BASE}/scan", data=dark_raw, timeout=30)
        assert r.status_code == 200 and r.json()["matches"][0] == "Velvet", r.text
        print("PASS dark Velvet rescued (q10):", r.json())

        # Real Kaggle phone denim + hard negative rejection
        for fname, expect in [
            ("denim_D1_denim30.jpg", "Denim"),
            ("fleece_D2_fleece117.jpg", None),
            ("cord_D2_cord211.jpg", None),
            ("canvas_D2_canvas311.jpg", None),
        ]:
            raw = (ROOT / "datasets/phone_test/kaggle" / fname).read_bytes()
            r = s.post(f"{BASE}/scan", data=raw, timeout=30)
            assert r.status_code == 200, r.text
            d = r.json()
            print(f"  kaggle/{fname:26} -> {d}")
            if expect:
                assert d["matches"] and d["matches"][0] == expect, d
            else:
                assert not d["matches"] and d["warning"], d
        print("PASS Kaggle phone denim accepted & hard negatives rejected")

        # Corrupt (422) and oversized (413) upload guards
        assert s.post(f"{BASE}/scan", data=b"not an image").status_code == 422
        assert s.post(f"{BASE}/scan", data=b"\x00" * (10 * 1024 * 1024 + 10)).status_code == 413
        print("PASS corrupt (422) and oversized (413) upload guards")

        # Phase 6.2 /detect endpoint (hole + stain bounding boxes)
        assert requests.post(f"{BASE}/detect", data=b"123", headers={"Origin": BASE}).status_code == 401
        r_clean = s.post(f"{BASE}/detect", data=(ROOT / "demo/01_denim_swatch.jpg").read_bytes(), timeout=30)
        assert r_clean.status_code == 200 and r_clean.json()["enabled"] and r_clean.json()["boxes"] == [], r_clean.text
        r_hole = s.post(f"{BASE}/detect", data=(ROOT / "demo/10_defect_hole.jpg").read_bytes(), timeout=30)
        assert r_hole.status_code == 200, r_hole.text
        hb = r_hole.json()["boxes"]
        assert hb and hb[0]["label"] == "hole" and 0 <= hb[0]["x"] <= 1 and 0 < hb[0]["w"] <= 1, hb
        r_stain = s.post(f"{BASE}/detect", data=(ROOT / "demo/11_defect_stain.jpg").read_bytes(), timeout=30)
        assert r_stain.status_code == 200 and any(b["label"] == "stain" for b in r_stain.json()["boxes"]), r_stain.text
        assert s.post(f"{BASE}/detect", data=b"not an image").status_code == 422
        assert s.post(f"{BASE}/detect", data=b"\x00" * (10 * 1024 * 1024 + 10)).status_code == 413
        print(f"PASS /detect hole={hb[0]} stain_n={len(r_stain.json()['boxes'])} clean=0 guards=401/422/413")

        # Dashboard history (no image storage)
        dash = s.get(f"{BASE}/dashboard").json()
        assert dash["count"] == 9, dash["count"]
        print("PASS dashboard history count:", dash["count"])

        # Logout
        assert s.post(f"{BASE}/logout").status_code == 200
        assert s.get(f"{BASE}/dashboard").status_code == 401
        print("PASS logout revokes session")

        if "--browser" in sys.argv:
            subprocess.run(["node", str(ROOT/"test_ui.cjs")], cwd=tmp,
                           env={**env, "LOOP_TEST_URL":BASE}, check=True, timeout=180)
        print("\nALL PHASE 4 LIVE-HTTP STAGING CHECKS PASSED.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait()
