from pathlib import Path
import evaluate
from fashionclip import encode_labels, predict

LABELS = ['Denim','Lace','Velvet','Satin']
if __name__=='__main__':
    evaluate.root=Path('visual_pilot')
    assert len(list(evaluate.root.glob('*.jpg')))==60
    vectors=encode_labels(LABELS)
    evaluate.evaluate(lambda path: predict(path,LABELS,vectors),'visual')
