from io import BytesIO
from functools import lru_cache
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi import Depends
from starlette.middleware.trustedhost import TrustedHostMiddleware
import accounts
from starlette.concurrency import run_in_threadpool
from PIL import Image
from catalog import CATALOG as PROJECTS

ROOT=Path(__file__).parent
SAMPLES={'Denim':'Denim_01','Satin':'Satin_09','Velvet':'Velvet_00','Lace':'Lace_00'}
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
lock=Lock()
accounts.initialize()
app.include_router(accounts.router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost','testserver'])

@app.middleware('http')
async def local_only(request: Request, call_next):
    if request.method=='POST' and request.headers.get('origin', str(request.base_url).rstrip('/')) != str(request.base_url).rstrip('/'):
        return JSONResponse({'detail':'Invalid origin'},status_code=403)
    response=await call_next(request)
    response.headers['Cache-Control']='no-store'
    response.headers['X-Frame-Options']='DENY'
    response.headers['X-Content-Type-Options']='nosniff'
    return response

@app.get('/')
@app.get('/index.html')
def landing(request:Request):
    if accounts.current(request):
        return RedirectResponse('/studio')
    return FileResponse(ROOT/'web'/'auth.html')

@app.get('/studio')
def studio(request:Request):
    if not accounts.current(request):
        return RedirectResponse('/?mode=login')
    return FileResponse(ROOT/'web'/'index.html')


@app.get('/sample/{label}')
def sample(label:str):
    if label not in SAMPLES:
        raise HTTPException(404)
    return FileResponse(ROOT/'visual_pilot'/(SAMPLES[label]+'.jpg'))

@app.get('/projects',dependencies=[Depends(accounts.required)])
def projects():
    return PROJECTS

@lru_cache(maxsize=1)
def model():
    from screening import ACTIVE, build
    return ACTIVE,build(ACTIVE)

def analyze(raw):
    from screening import studio_rank,quality
    from fashionclip import image_vector
    try:
        with Image.open(BytesIO(raw)) as im:
            if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>24000000:
                raise HTTPException(422,'Choose a JPEG, PNG or WebP under 24 megapixels.')
            im.verify()
        warning=quality(BytesIO(raw))
        if warning:
            return dict(matches=[],warning=warning)
        with lock:
            labels,vectors=model()
            matches,warning=studio_rank(image_vector(BytesIO(raw)),labels,vectors)
        return dict(matches=[] if warning else matches,warning=warning)
    except (OSError,ValueError,Image.DecompressionBombError,SyntaxError):
        raise HTTPException(422,'Could not read that photo. Try another file.')

@app.post('/scan')
async def scan(request:Request, uid:int=Depends(accounts.required)):
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>10*1024*1024:
            raise HTTPException(413,'Choose a photo under 10 MB.')
        data.extend(chunk)
    result=await run_in_threadpool(analyze,bytes(data))
    await run_in_threadpool(accounts.record_scan,uid,result['matches'])
    return result

@app.get('/{asset}')
def static_file(asset:str):
    if asset not in {'projects-a.png','projects-b.png','tailwind.js','tailwind-license.txt','studio.js','studio.css','auth.js','auth.css'}:
        raise HTTPException(404)
    return FileResponse(ROOT/'web'/asset)

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8765)
