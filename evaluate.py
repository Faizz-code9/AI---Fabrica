from pathlib import Path
import csv,collections,sys
root=Path('evaluation')
def evaluate(predict,name):
 counts=collections.defaultdict(collections.Counter)
 with (root/(name+'.csv')).open('w',newline='') as f:
  writer=csv.writer(f)
  writer.writerow(['file','actual','prediction','score'])
  for p in sorted(root.glob('*.jpg')):
   label=p.stem.split('_')[0]
   pred,score=predict(p)
   counts[label][pred]+=1
   writer.writerow([p.name,label,pred,score])
 for label,row in counts.items():print(label,row)
 print('Correct',sum(row[label] for label,row in counts.items()))
if __name__=='__main__':
 from classify import classify,load_classifier
 model=load_classifier()
 evaluate(lambda p:classify(model,p)[0],'cnn')
