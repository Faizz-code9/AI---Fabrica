from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor
root=Path('marqo')
root.mkdir(exist_ok=True)
def download(name):
    url='https://huggingface.co/Marqo/marqo-fashionCLIP/resolve/main/'+name
    path=root/Path(name).name
    if path.exists():return
    with requests.get(url,stream=True,timeout=90) as r:
        r.raise_for_status()
        with path.with_suffix('.part').open('wb') as f:
            for chunk in r.iter_content(1024*512): f.write(chunk)
        path.with_suffix('.part').replace(path)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(download,['tokenizer.json','onnx/vision_model_quantized.onnx','onnx/text_model_quantized.onnx']))
