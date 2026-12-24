from pathlib import Path
import csv, time, io
import numpy as np
from fashionclip import image_vector
root=Path('expanded')
files=sorted(Path('visual_pilot').glob('*.jpg'))+[root/row[0] for row in csv.reader((root/'sources.csv').open(encoding='utf8'))]
cache=root/'vectors'
cache.mkdir(exist_ok=True)
pending=files.copy()
deadline=time.monotonic()+300
while pending and time.monotonic()<deadline:
    for p in pending.copy():
        if not p.exists(): continue
        out=cache/(p.stem+'.npy')
        if not out.exists(): np.save(out,image_vector(io.BytesIO(p.read_bytes())))
        pending.remove(p)
    if pending:time.sleep(2)
if pending:print('Missing:',pending)
