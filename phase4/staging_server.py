"""Isolated Phase 4 staging server on http://127.0.0.1:8766/ using unfreeze_last2_best.pt (fp32 + q10).
Does NOT modify live server.py (8765), screening.py, or experiment/clip_head.npz.
Run in conda env 'aifabric':
    C:\\Users\\acer\\miniconda3\\envs\\aifabric\\python.exe phase4/staging_server.py
"""
import os
import sys
from threading import Lock
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Isolate staging accounts DB completely from live user accounts.
staging_data = Path(os.environ.get("LOOP_STAGE_DIR", ROOT / "phase4" / "staging_data"))

import accounts  # noqa: E402
from catalog import CATALOG as PROJECTS  # noqa: E402
from phase4.fp32_backend import StagingModel  # noqa: E402

SAMPLES = {"Denim": "Denim_01", "Satin": "Satin_09", "Velvet": "Velvet_00", "Lace": "Lace_00"}
STATIC = {"projects-a.png", "projects-b.png", "tailwind.js", "tailwind-license.txt", "studio.js", "studio.css", "auth.js", "auth.css"}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
accounts.DB = staging_data / "TextileLoopAI" / "accounts.sqlite3"
accounts.COOKIE = "loop_staging_session"
accounts.initialize()
app.include_router(accounts.router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method == "POST" and request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/"):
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
    return response


_model = None
_load_lock = Lock()


def model() -> StagingModel:
    global _model
    with _load_lock:
        if _model is None:
            _model = StagingModel(device="cpu", dark_thresh=10.0, margin=0.0)
        return _model


@app.get("/health")
def health():
    return {"status": "ok", "model": "unfreeze_last2_best.pt", "precision": "fp32", "dark_thresh": 10.0}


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
    return FileResponse(ROOT / "visual_pilot" / (SAMPLES[label] + ".jpg"))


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
        return {"matches": out["matches"], "warning": out["warning"], "scores": out.get("scores", {}), "defect": out.get("defect")}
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
