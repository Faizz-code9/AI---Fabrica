import requests, collections,json
api='https://www.kaggle.com/api/v1/datasets/'
repo='fabricclassbd/fabric-classification'
token=''
files=[]
for _ in range(22):
 r=requests.get(api+'list/'+repo,params={'pageSize':200,'pageToken':token},timeout=25)
 if not r.text.startswith('{'):print(r.status_code,r.text[:50]);break
 d=r.json()
 files.extend(i['name'] for i in d['datasetFiles'])
 token=d.get('nextPageToken')
 if not token:break
print(len(files),files[:2],collections.Counter(p.rsplit('/',1)[0] for p in files).most_common(10))
open('experiment/kaggle_files.json','w').write(json.dumps(files))
