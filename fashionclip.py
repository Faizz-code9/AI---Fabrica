import sys
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'.runtime'))
import onnxruntime as ort
import numpy as np
import json
from PIL import Image, ImageOps
root=base/'marqo'
labels=['Cotton','Denim','Nylon','Polyester','Silk','Wool']
options=ort.SessionOptions()
options.intra_op_num_threads=2
def session(kind):
    return ort.InferenceSession(str(root/(kind+'_model_quantized.onnx')),options,providers=['CPUExecutionProvider'])
def encode(model,**inputs):
    x=model.run(None,{k.name:inputs[k.name] for k in model.get_inputs()})[0]
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
# CLIP byte-pair encoding for the fixed English ASCII prompts.
token_model=json.loads((root/'tokenizer.json').read_text(encoding='utf8'))['model']
vocab=token_model['vocab']
ranks={tuple(pair.split()):i for i,pair in enumerate(token_model['merges'])}
def word_ids(word):
    parts=list(word)
    parts[-1]+='</w>'
    while len(parts)>1:
        rank,i=min((ranks.get(pair,float('inf')),i) for i,pair in enumerate(zip(parts,parts[1:])))
        if rank==float('inf'):
            break
        parts[i:i+2]=[parts[i]+parts[i+1]]
    return [vocab[token] for token in parts]

def prompts(strings):
    ids=np.zeros((len(strings),77),np.int64)
    for i,prompt in enumerate(strings):
        tokens=[49406]+[n for word in prompt.lower().split() for n in word_ids(word)]+[49407]
        ids[i,:len(tokens)]=tokens
    return encode(session('text'),input_ids=ids,attention_mask=(ids!=0).astype(np.int64))

def encode_labels(labels):
    return prompts(['a photo of '+name+' fabric' for name in labels])

vision=session('vision')
def image_vector(path):
    with Image.open(path) as im:
        rgb=ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'),(224,224),Image.Resampling.BICUBIC)
    arr=(np.asarray(rgb)/255-[.48145466,.4578275,.40821073])/[.26862954,.26130258,.27577711]
    v=encode(vision,pixel_values=arr.transpose(2,0,1)[None].astype('float32'))
    return v[0]

def predict(path, labels=labels, text=None):
    if text is None:
        text=encode_labels(labels)
    scores=image_vector(path)@text.T
    return labels[scores.argmax()],float(scores.max())
if __name__=='__main__':
    if sys.argv[1:]:
        text=encode_labels(labels)
        for path in sys.argv[1:]:print(path,predict(path,labels,text))
    else:
        from evaluate import evaluate
        text=encode_labels(labels)
        evaluate(lambda p:predict(p,labels,text),'fashionclip')
