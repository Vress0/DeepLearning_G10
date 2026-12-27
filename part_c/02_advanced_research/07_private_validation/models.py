"""Download only pinned, ungated safetensors with no remote Python code."""
from pathlib import Path
import json,urllib.request,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).parent/'private'/'backbones'
def fetch(m):
 try:
  path=root/m.split('/')[-1];path.mkdir(parents=True,exist_ok=True)
  info=path/'info.json'
  if not info.exists():
   u=urllib.request.urlopen('https://huggingface.co/api/models/'+m+'?blobs=true',timeout=15);info.write_bytes(u.read())
  j=json.loads(info.read_text())
  license=j['cardData'].get('license')
  print(m,j['sha'],license,flush=True)
  assert license in ['apache-2.0','mit'] and not j['gated']
  if '--download' not in sys.argv:return
  for f in j['siblings']:
   name=f['rfilename']
   if name not in ['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt']:continue
   out=path/name
   if out.is_file():continue
   temp=out.with_suffix(out.suffix+'.part')
   with urllib.request.urlopen('https://huggingface.co/'+m+'/resolve/'+j['sha']+'/'+name,timeout=100) as response:
    assert response.status==200
    with temp.open('wb') as w:
     for chunk in iter(lambda:response.read(2**20),b''):w.write(chunk)
   assert temp.stat().st_size==f['size']
   if name.endswith('safetensors'):
    with temp.open('rb') as w:assert hashlib.file_digest(w,'sha256').hexdigest()==f['lfs']['sha256']
   temp.replace(out)
   print(m,name,out.stat().st_size,flush=True)
 except Exception as e:print(m,type(e).__name__,str(e).split('?')[0][:120],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as p:list(p.map(fetch,['HuggingFaceTB/SmolLM2-135M','answerdotai/ModernBERT-base','FacebookAI/roberta-base']))
