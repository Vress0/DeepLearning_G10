from union import stacked
from retrieval import signal_mix,link
from projection import corrected
from family import modify
from representations import hidden
from common13 import *
import base64,inspect,io,sys,re
def freeze():
 t=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 a,k,d,y,parts=external();used=pd.concat([d,t.loc[old('external11')['ids']]])
 available=t.loc[~t.text.isin(used.text)&~t.index.isin(used.index)].copy()
 available['fresh']=~(available.ancestry_group_id.isin(used.ancestry_group_id)|available.prompt_id.isin(used.prompt_id))
 picked=pd.concat([available[available.fresh]]+[g.sample(min(100,len(g)),random_state=1351) for _,g in available[~available.fresh].groupby('model')]).sample(frac=1,random_state=1351)
 assert picked.index.is_unique and not picked.index.isin(used.index).any() and picked.fresh.sum()==696 and picked.model.nunique()==18
 picked[['fresh']].to_csv(P/'confirm_ids.csv');return list(picked.index)
def component():
 z=np.load(P/'depth-fit.npz');buf=io.BytesIO()
 np.savez_compressed(buf,mu=z['pairlevels_mu'],sd=z['pairlevels_sd'],w=z['pairlevels_W'])
 worker='import numpy as np\n'+inspect.getsource(hidden)+'\n'+Path('aligned_worker.py').read_text()
 compile(worker,'worker','exec')
 code='from sklearn.feature_extraction.text import TfidfVectorizer\nF=["gemini-3.7-flash","gemini-3.8-flash"]\nAXIS='+repr(base64.b64encode(buf.getvalue()).decode())+'\nFLASH_WORKER='+repr(worker)+'\n'
 code+='\n'.join(inspect.getsource(f) for f in [modify,corrected,link,signal_mix,stacked])+Path('aligned.py').read_text()
 # Isolate Flash constants. V12's LoRA hook uses F.linear from torch.nn.functional.
 code=''.join(line if line.startswith(('AXIS=','FLASH_WORKER=')) else re.sub(r'\bF\b','FLASH_LABELS_13',line) for line in code.splitlines(True))
 compile(code,'extra','exec')
 return code
def audit(ids):
 return """def validate13():
    global flash13
    root=Path('/kaggle/input')
    comp=locate(root,'test.csv',('/name-that-llm/',)).parent
    data=pd.read_csv(locate(root,'train_competition_format.csv'),dtype=str,keep_default_na=False,usecols=['id','text'])
    wanted=%r
    inp=data.set_index('id').loc[wanted].reset_index() if wanted else data.sample(4000,random_state=6709).reset_index(drop=True)
    inp['id']=np.random.default_rng(8443).permutation([f'unlabeled-{i:04d}' for i in range(len(inp))])
    sample=inp[['id']].sample(frac=1,random_state=401).reset_index(drop=True)
    sample['model']=pd.Series(index=sample.index,dtype=inp.id.dtype)
    fn=flash13
    def read(p,g,l,*args):
        q=fn(p,g,l,*args)
        np.savez('/kaggle/working/replay.npz',ids=inp.id.to_numpy(str),labels=l,base=p,adjusted=q,g=g,before=blend_batch(p,g,.15),after=blend_batch(q,g,.15))
        return q
    flash13=read
    ship(inp,sample,comp,root,Path('/kaggle/working'))
validate13()"""%ids
def stress():
 return """def extra_tests():
    import torch
    assert torch.cuda.device_count()==2
    p=np.zeros((4,18));p[:,7:9]=[.49,.51];l=LABELS
    txt=['A river meets a tributary as it flows. '*2400, 'A river meets a pattern.','Two rivers meet by sea.','The river always flows.']
    g=np.array([1,1,2,2]);m={}
    with tempfile.TemporaryDirectory() as home:
        arg=(Path('/kaggle/input'),Path(home))
        assert np.array_equal(p,flash13(p,g,l,txt,*arg,lambda:1,m))
        assert np.array_equal(p[:1],flash13(p[:1],np.array([-1]),l,txt[:1],*arg,lambda:4000,m))
        pp=np.tile(p,(560,1))
        assert np.array_equal(pp,flash13(pp,np.repeat(np.arange(1120),2),l,txt*560,*arg,lambda:3000,m))
        out=flash13(p,g,l,txt,*arg,lambda:4000,m)
        assert m['flash13']['state']=='applied' and np.isfinite(out).all()
        df=pd.DataFrame(dict(id=['x','y','j','u'],text=txt))
        sample=df[['id']].iloc[::-1].reset_index(drop=True);sample['model']='x'
        result=write_submission(df,sample,out,Path(home)/'s.parquet')
        assert result.id.tolist()==sample.id.tolist()
        Path('stress.json').write_text(json.dumps(m))
extra_tests()"""
def build():
 base=W/'package-k-contrast'
 assert sha(base/'v12.ipynb')=='1d79bb07b346e3554fe2a9561e316f28ee6ea3bcacd481d863160f2a7a7e78f9'
 nb=json.load(open(base/'v12.ipynb'));c=cells(base/'v12.ipynb')
 title='G10 V13 Flash Context'
 credits="""G10 V13 Flash Context. Private offline research. Frozen Qwen3-4B-Base, Apache 2.0, layers 8, 18 and 30. Derived Flash coefficients under CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ from c0nn1e/ntl-gemini-37-38-flash-matched-pairs (CC BY-SA 4.0), alperen5252525/ntl-vertex-gemini-proxy-gpt-generations and davidpiln/ntl-vertex-gemini-gen (both CC BY 4.0) on Kaggle. Modified by G10 with topic filtering and matched linear projection. Reciprocal retrieval inspired by https://www.kaggle.com/code/mizeroluckygall/name-that-llm-flash-morphology-gate-on-0-756 . All V12 credits below.\n\n"""+''.join(nb['cells'][0]['source'])
 ids=freeze();s='            p=blend_batch(p,clusters,params[\'exempt\'])'
 assert c[-2].count(s)==1
 workflow=c[-2].replace(s,'            p=flash13(p,clusters,LABELS,texts,root,tmp,left,meta)\n'+s)
 common=c[:-2]+[component(),workflow]
 for name,label,entry in [('flash-context',title,c[-1]),('scale','G10 V13 Scale',audit(None)),('confirm','G10 V13 Confirm',audit(ids)),('audit-smoke','G10 V13 Audit Smoke',stress())]:
    if name!='flash-context':
        name+='-fixed'
        label+=' Fixed'
    pkg=(Path('.') if name=='flash-context' else P)/('package-'+name);pkg.mkdir(exist_ok=True)
    md=json.load(open(base/'kernel-metadata.json'));md.update(id='shenryan/g10-v13-'+name,title=label,code_file='v13.ipynb')
    if name in ('scale-fixed','confirm-fixed'):md['dataset_sources']+=['alisheryusufov/name-that-llm-13k-api-responses-with-provenance']
    note=credits
    nb['cells']=[dict(cell_type='markdown',metadata={},id='credit',source=note.splitlines(True))]
    for x in common+[entry]:
        compile(x,name,'exec')
        nb['cells'].append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],id=h(x)[:10],source=x.splitlines(True)))
    for f,v in [('kernel-metadata.json',md),('v13.ipynb',nb)]:
        content=json.dumps(v,ensure_ascii=False,indent=1);path=pkg/f
        if (P/(name+'-v1/push.json')).exists():assert path.read_text()==content
        else:path.write_text(content)
    print(pkg,len(ids),sha(pkg/'v13.ipynb'))
    assert cells(pkg/'v13.ipynb')[:-1]==cells(Path('package-flash-context/v13.ipynb'))[:-1]
if __name__=='__main__':build()
