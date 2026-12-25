"""Screening heuristics for the interactive prototype."""
import numpy as np
from PIL import Image, ImageOps
from fashionclip import prompts

BASE = ['Denim','Lace','Velvet','Satin']
CANDIDATES = BASE + ['Corduroy','Fleece','Mesh','Chiffon','Knitted']
ACTIVE = BASE
NEGATIVE = ['flower','building','food','car','animal','landscape','electronics','paper','wood','metal']

def quality(path):
    with Image.open(path) as im:
        if min(im.size)<150:
            return 'Image too small. Take a closer, higher-resolution photo.'
        gray=np.asarray(ImageOps.fit(im.convert('L'),(224,224)),dtype=float)
    if gray.mean()<18 or gray.mean()>242:
        return 'Very dark or bright image. Try even lighting.'
    center=gray[1:-1,1:-1]
    lap=4*center-gray[2:,1:-1]-gray[:-2,1:-1]-gray[1:-1,2:]-gray[1:-1,:-2]
    if lap.var()<4:
        return 'Little visible detail. Refocus on a textured area.'

def build(labels):
    excluded=[label for label in CANDIDATES if label not in labels]+['terry cloth']
    return prompts(['a photo of '+s+' fabric' for s in labels]+
                   ['a photo of '+s for s in NEGATIVE]+
                   ['a photo of '+s+' fabric' for s in excluded])

def rank(vector, labels, matrix):
    scores=vector@matrix.T
    best=np.argsort(-scores[:len(labels)])[:3]
    reason=''
    if scores.argmax()>=len(labels)+len(NEGATIVE):
        reason='Possible unsupported fabric'
    elif scores[len(labels):].max()>=scores[best[0]]:
        reason='Possible non-fabric photo'
    elif scores[best[0]]<0.20 or scores[best[0]]-scores[best[1]]<0.01:
        reason='Uncertain match'
    return [labels[i] for i in best],reason

from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def classifier():
    path=Path(__file__).resolve().parent/'experiment'/'clip_head.npz'
    if not path.exists():
        return None
    with np.load(path,allow_pickle=False) as f:
        return f['labels'], f['weights'], f['bias']

def studio_rank(vector, labels, matrix):
    head=classifier()
    if head is None:
        return rank(vector,labels,matrix)
    names,weights,bias=head
    scores=weights@vector+bias
    order=names[np.argsort(-scores)].tolist()
    semantic=matrix@vector
    best=int(semantic.argmax())
    if len(labels)<=best<len(labels)+len(NEGATIVE):
        return [],'Possible non-fabric photo'
    if order[0]=='Other':
        return [],'Possible unsupported fabric'
    return [name for name in order if name in labels][:3],''
