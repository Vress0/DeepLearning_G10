from kaggle import api
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
p=Path(__file__).resolve().parent/'private'
o=p/'official-20261220-010003'
def get(name):return json.load(open(o/(name+'.json')))
def save(n,x): (p/n).write_text(json.dumps(x,default=str,ensure_ascii=False,indent=1))
def pull(ref):
 try:
  d=p/'notebooks'/ref.replace('/','__');d.mkdir(parents=True,exist_ok=True)
  if not (d/'kernel-metadata.json').exists():api.kernels_pull(ref,str(d),metadata=True)
  print('pulled',ref,flush=True)
 except Exception as e:print(ref,type(e).__name__,str(e)[:100])
def discussion(tid):
 try:
  d=api.competition_list_topic_messages('name-that-llm',tid)
  save(f'discussion-{tid}.json',d.to_dict())
 except Exception as e:print(tid,str(e)[:100])
if __name__=='__main__':
 with ThreadPoolExecutor(4) as pool:
  tasks=[pool.submit(discussion,t['id']) for t in get('topics')['topics'] if t['id'] not in [769877,770147]]
  tasks+=[pool.submit(pull,k['ref']) for k in get('code')]
  for page in range(2,6):
   try:
    ks=api.kernels_list(competition='name-that-llm',sort_by='voteCount',page=page)
    save(f'code-{page}.json',[k.to_dict() for k in ks])
    ts=api.competition_list_topics('name-that-llm',page=page)
    save(f'topics-{page}.json',ts.to_dict())
   except Exception as e:print(str(e)[:120])
