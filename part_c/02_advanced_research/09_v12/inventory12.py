from pathlib import Path
import json,hashlib,pandas as pd
P=Path('private');O=Path('results');V=Path('../08_v11');OLD=V/'private'
def sha(f):
 with f.open('rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def cells(p):
 return [''.join(c['source']).strip() for c in json.loads(Path(p).read_text())['cells'] if c['cell_type']=='code']
def h(x):return hashlib.sha256(x.encode()).hexdigest()
def roster():
 a=[];b=[];deps=[]
 for k in ('A','B','C','U','V11'):
    path=P/'public'/k
    m=json.load(open(path/'kernel-metadata.json'));f=path/m['code_file']
    p=next(path.glob('[3]*.ipynb'),f)
    src=cells(p);body='\n\n'.join(src)
    (path/'exact.py').write_text(body)
    if k=='V11':assert src==cells(V/'package-paired-readers/v11.ipynb')
    print(k,p.name[:20],len(src),len(body),src==cells(f))
    a.append([k,m['id'],p.stem if p!=f else ('385324405' if k=='V11' else ''),sha(p),h(body),src==cells(f),len(src)])
    b.extend((k,i,len(c),h(c)) for i,c in enumerate(src))
    for d in ('model','dataset','kernel'):
        deps.extend((k,d,n) for n in m[d+'_sources'])
 pd.DataFrame(a,columns='key ref script_id file_sha code_sha same_as_sdk cells'.split()).to_csv(O/'releases.csv',index=False)
 pd.DataFrame(b,columns='key cell length sha'.split()).to_csv(O/'cells.csv',index=False)
 pd.DataFrame(deps,columns='key type ref'.split()).to_csv(O/'deps.csv',index=False)
if __name__=='__main__':roster()
