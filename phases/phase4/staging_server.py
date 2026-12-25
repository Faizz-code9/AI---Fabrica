"""Isolated Phase 4 staging server on http://127.0.0.1:8766/ using unfreeze_last2_best.pt (fp32 + q10).
Does NOT modify live server.py (8765), screening.py, or experiment/clip_head.npz.
Run in conda env 'aifabric':
    C:\\Users\\acer\\miniconda3\\envs\\aifabric\\python.exe phases/phase4/staging_server.py
"""
import os
import logging
from importlib.util import find_spec
import sys
from io import BytesIO
import time
from threading import Lock
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Isolate staging accounts DB completely from live user accounts.
staging_data = Path(os.environ.get("LOOP_STAGE_DIR", ROOT / "phases" / "phase4" / "staging_data"))

import accounts  # noqa: E402
from catalog import CATALOG as PROJECTS  # noqa: E402
from phases.phase4.fp32_backend import StagingModel  # noqa: E402

SAMPLES = {"Denim": "Denim_01", "Satin": "Satin_09", "Velvet": "Velvet_00", "Lace": "Lace_00"}
STATIC = {"projects-a.png", "projects-b.png", "tailwind.js", "tailwind-license.txt", "studio.js", "studio.css", "auth.js", "auth.css"}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
accounts.DB = staging_data / "TextileLoopAI" / "accounts.sqlite3"
accounts.COOKIE = "loop_staging_session"
accounts.initialize()
app.include_router(accounts.router)
_allowed_hosts = ["127.0.0.1", "localhost", "testserver"]
_extra_hosts = [h.strip() for h in os.environ.get("LOOP_ALLOWED_HOSTS", "").split(",") if h.strip()]
if os.environ.get("LOOP_TUNNEL") == "1":
    for _h in ("*.trycloudflare.com", "*.ngrok-free.app", "*.ngrok-free.dev"):
        if _h not in _extra_hosts:
            _extra_hosts.append(_h)
_allowed_hosts.extend(_extra_hosts)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts)


def _expected_origin(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto")
    host = request.headers.get("host")
    if _extra_hosts and proto in ("http", "https") and host:
        return f"{proto}://{host}".rstrip("/")
    return str(request.base_url).rstrip("/")


@app.middleware("http")
async def local_only(request: Request, call_next):
    expected = _expected_origin(request)
    if request.method == "POST" and request.headers.get("origin", expected) != expected:
        return JSONResponse({"detail": "Invalid origin"}, status_code=403)
    response = await call_next(request)
    if request.url.path.endswith((".png", ".jpg", ".webp")):
        response.headers["Cache-Control"] = "private, max-age=3600"
    else:
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Model-Version"] = "unfreeze_last2_fp32_q10"
    response.headers["X-Fabric-Review"] = "satin"
    if request.url.path == "/projects" and YOLO_PATH.is_file() and find_spec("ultralytics"):
        response.headers["X-Defect-Preview"] = "hole,stain"
    return response


_model = None
_load_lock = Lock()
_yolo = None
_yolo_lock = Lock()
YOLO_PATH = ROOT / "phases" / "phase6" / "fabrid_yolo_best.pt"
YOLO_CONF = 0.35
# Ship only the two reliable FabriD classes (hole mAP50=0.515, stain mAP50=0.470);
# exclude weaker needle mark (0.233) & missing yarn (0.111) to avoid false alarms on weave lines.
YOLO_CLASSES = [1, 3]


def model() -> StagingModel:
    global _model
    with _load_lock:
        if _model is None:
            _model = StagingModel(device="cpu", dark_thresh=10.0, margin=0.0)
        return _model


def yolo_detector():
    global _yolo
    with _yolo_lock:
        if _yolo is None and YOLO_PATH.exists():
            from ultralytics import YOLO
            _yolo = YOLO(str(YOLO_PATH))
        return _yolo


def detect_bytes(raw: bytes, conf: float = YOLO_CONF) -> dict:
    det = yolo_detector()
    if det is None:
        return {"boxes": [], "enabled": False, "inference_ms": 0.0}
    with Image.open(BytesIO(raw)) as im:
        if im.format not in ("JPEG", "MPO", "PNG", "WEBP") or im.width * im.height > 24_000_000:
            raise ValueError("Choose a JPEG, PNG or WebP under 24 megapixels.")
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    w, h = rgb.size
    t0 = time.perf_counter()
    with _yolo_lock:
        res = det.predict(rgb, imgsz=640, conf=conf, iou=0.45, classes=YOLO_CLASSES, device="cpu", verbose=False)[0]
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    boxes = []
    if res.boxes is not None and len(res.boxes):
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy() if res.boxes.cls is not None else [0] * len(confs)
        names = res.names or {}
        for (x1, y1, x2, y2), c, cid in zip(xyxy, confs, clss):
            bx, by = max(0.0, x1 / w), max(0.0, y1 / h)
            bw, bh = min(1.0 - bx, (x2 - x1) / w), min(1.0 - by, (y2 - y1) / h)
            if bw > 0.005 and bh > 0.005:
                boxes.append({
                    "x": round(float(bx), 4),
                    "y": round(float(by), 4),
                    "w": round(float(bw), 4),
                    "h": round(float(bh), 4),
                    "conf": round(float(c), 3),
                    "label": str(names.get(int(cid), "defect")),
                })
    boxes.sort(key=lambda b: b["conf"], reverse=True)
    return {"boxes": boxes[:12], "enabled": True, "inference_ms": ms}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "unfreeze_last2_best.pt",
        "precision": "fp32",
        "dark_thresh": 10.0,
        "spot_detector": YOLO_PATH.exists(),
    }


@app.get("/")
@app.get("/index.html")
def landing(request: Request):
    if accounts.current(request):
        return RedirectResponse("/studio")
    return FileResponse(ROOT / "web" / "auth.html")


@app.get("/studio")
def studio(request: Request):
    if not accounts.current(request):
        return RedirectResponse("/?mode=login")
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/sample/{label}")
def sample(label: str):
    if label not in SAMPLES:
        raise HTTPException(404)
    return FileResponse(ROOT / "datasets" / "visual_pilot" / (SAMPLES[label] + ".jpg"))


@app.get("/projects", dependencies=[Depends(accounts.required)])
def projects():
    return PROJECTS


def analyze(raw: bytes) -> dict:
    try:
        backend = model()
    except Exception as exc:
        raise HTTPException(503, "Scanner unavailable. Choose your fabric manually or retry later.") from exc
    try:
        out = backend.analyze_bytes(raw)
        run_det = (not out["warning"]) or out["warning"] == "Possible unsupported fabric"
        det = {"boxes": [], "enabled": False}
        if run_det and YOLO_PATH.is_file():
            try:
                det = detect_bytes(raw)
            except Exception:
                # Optional localization must not discard a successful fabric scan.
                logging.exception("Defect localization unavailable")
        return {
            "matches": out["matches"],
            "warning": out["warning"],
            "scores": out.get("scores", {}),
            "defect": out.get("defect"),
            "boxes": det["boxes"],
            "detector_available": det["enabled"] if run_det else None,
        }
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, "Could not read that photo. Try another file.")


@app.post("/detect")
async def detect(request: Request, uid: int = Depends(accounts.required)):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 10 * 1024 * 1024:
            raise HTTPException(413, "Choose a photo under 10 MB.")
        data.extend(chunk)
    try:
        return await run_in_threadpool(detect_bytes, bytes(data))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, "Could not read that photo. Try another file.")


@app.post("/scan")
async def scan(request: Request, uid: int = Depends(accounts.required)):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 10 * 1024 * 1024:
            raise HTTPException(413, "Choose a photo under 10 MB.")
        data.extend(chunk)
    result = await run_in_threadpool(analyze, bytes(data))
    await run_in_threadpool(accounts.record_scan, uid, result["matches"])
    return result


@app.get("/{asset}")
def static_file(asset: str):
    if asset not in STATIC:
        raise HTTPException(404)
    return FileResponse(ROOT / "web" / asset)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("LOOP_STAGE_PORT", 8766)))
