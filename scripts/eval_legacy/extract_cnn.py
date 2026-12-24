import os, time
os.environ.update(TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='1',OMP_NUM_THREADS='2',TF_ENABLE_ONEDNN_OPTS='0')
import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
from tensorflow.keras import applications as apps
for name,arch,scale in [('mobile',apps.MobileNetV2,apps.mobilenet_v2.preprocess_input),('efficient',apps.EfficientNetB0,apps.efficientnet.preprocess_input)]:
    try:
        model=arch(input_shape=(224,224,3),weights='imagenet',include_top=False,pooling='avg')
        infer=tf.function(lambda x:model(x,training=False),input_signature=[tf.TensorSpec((None,224,224,3),tf.float32)])
        for folder in ('visual_pilot','expanded','holdout'):
            out=Path('experiment')/name/folder
            out.mkdir(parents=True,exist_ok=True)
            images=[p for p in sorted(Path(folder).glob('*.jpg')) if not (out/(p.stem+'.npy')).exists()]
            for i in range(0,len(images),8):
                batch=images[i:i+8]
                arr=np.stack([np.asarray(ImageOps.fit(Image.open(p).convert('RGB'),(224,224),Image.Resampling.BICUBIC),np.float32) for p in batch])
                for p,x in zip(batch,infer(scale(arr)).numpy()):
                    np.save(out/(p.stem+'.npy'),x/np.linalg.norm(x))
            print(name,folder,len(images),flush=True)
    except Exception as e:
        print(name,repr(e)[:500])
