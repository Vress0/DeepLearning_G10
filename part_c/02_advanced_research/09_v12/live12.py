"""Run the actual published 4B readers locally. Cache each microbatch by input, labels and source hash."""
from inventory12 import *
import numpy as np,time,sys
sys.path.insert(0,str((P/'public/A').resolve()))
BASE=P/'Qwen3-4B-Base'
AT=P/'assets/ntl-atlas-bundle'
CL=P/'assets/ntl-classlm-gpt4'
G=['gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra']
def frames():
 x=pd.read_csv(next(OLD.glob('data/*13k*/train.csv')),dtype=str,keep_default_na=False).set_index('id')
 a=np.load(P/'external11.npz');d=x.loc[a['ids']]
 assert (a['labels'][a['y']]==d.model).all()
 h=x[~x.ancestry_group_id.isin(d.ancestry_group_id)&~x.prompt_id.isin(d.prompt_id)&~x.text.isin(d.text)&~x.evidence_tier.isin(['unverified_gateway','dated_qwen'])]
 gs=['gemini-3.7-flash','gemini-3.8-flash']
 sel=[]
 for names in (G,gs):
    t=h[h.model.isin(names)]
    pairs=t.groupby('ancestry_group_id').model.nunique()
    full=pairs[pairs==len(names)]
    if len(full)>=50:
        ids=full.sample(n=min(72,len(full)),random_state=177).index
        u=t[t.ancestry_group_id.isin(ids)].drop_duplicates(['ancestry_group_id','model'])
    else:u=t.sample(frac=1,random_state=17).drop_duplicates(['ancestry_group_id','model']).groupby('model').head(64)
    sel.append(u)
 return d,pd.concat(sel),a
def request(mode):
 import atlas_rules as ar
 if mode=='fold':
    z=np.load(P/'reference.npz');d=pd.read_csv(P/'assets/name-that-llm/train.csv',dtype=str).set_index('id').loc[z['ids']]
    c=[list(z['labels']).index(name) for name in G]
    take=d.model.isin(G)|(z['glm'][:,c].sum(1)>.09)
    return d[take][['text']].assign(a='',b='',part='train')
 d,e,a=frames()
 labels=list(a['labels']);p=a['final'];z=np.log(np.maximum(p,1e-14));ab=np.argsort(-p,axis=1)[:,:2]
 if mode=='clm':
    use=np.isin(a['labels'][ab[:,0]],G)
    out=pd.concat([d[use],e[e.model.isin(G)]])[['text']].copy()
    out['a']=out['b']=''
 else:
    rows,pairs,gaps=ar.request(d.reset_index(),z,ab[:,0],np.zeros(len(d),bool),labels,True)
    out=d.iloc[rows][['text']].copy();out['a'],out['b']=a['labels'][pairs].T
    extra=e[e.model.str.startswith('gemini')][['text']].copy()
    extra['a']='gemini-3.7-flash';extra['b']='gemini-3.8-flash'
    out=pd.concat([out,extra])
 out['part']=np.where(out.index.isin(d.index),'replay','reserve')
 assert out.index.is_unique
 return out
def run(mode):
 import torch,clm_member as cm,atlas_duel as ad
 from tokenizers import Tokenizer
 import importlib.util
 if importlib.util.find_spec('accelerate') is None:
    def local(base,dtype,device):
        return cm.AutoModelForCausalLM.from_pretrained(base,dtype=dtype,local_files_only=True,attn_implementation='sdpa').eval().to(device)
    cm.load_model=ad.load_model=local
 t=time.time();device='mps'
 key=mode;d=request(mode);mode='clm' if mode=='fold' else mode;print(mode,d.part.value_counts(),torch.__version__,cm.transformers.__version__)
 tag=h(('prefix288' if mode=='clm' else '')+''.join([sha(P/'public/A'/f) for f in ['atlas_duel.py','clm_member.py']])+d.to_csv()+json.load(open(P/'q4.json'))['sha'])
 folder=P/(mode+'-'+tag[:14]);folder.mkdir(exist_ok=True)
 if mode=='clm':
    H=json.load(open(CL/'ntl_classlm_head.json'));R=json.load(open(CL/'ntl_classlm_reference.json'))
    tok=Tokenizer.from_file(str(BASE/'tokenizer.json'))
    head=[tok.encode(H['prefix'].format(c=c),add_special_tokens=False).ids for c in G];assert head==H['prefix_ids']
    enc=lambda ids,c:(head[c]+ids,len(head[c]))
    tr=pd.read_csv(P/'assets/name-that-llm/train.csv',dtype=str).set_index('id')
    def ids(text):return [q.ids for q in tok.encode_batch(list(text),add_special_tokens=False)]
    ref=[v[:288] for v in ids(tr.loc[R['ids']].text)];assert ref==R['tok_ids']
    model=cm.load_model(str(BASE),torch.float16,device)
    assert cm.merge_lora(model,str(CL/'ntl_classlm_adapter.safetensors'),H['lora_scale'])==H['lora_modules']
    def read(seqs):
        raw=cm.read(model,seqs,enc,151643,device,4)
        return np.array([cm.feats(lp[:,:288]) if lp is not None else [np.nan]*54 for lp in raw])
    X=read(ref);pr=cm.head_proba(X,H);delta=abs(pr-R['p']).max()
    rec=dict(rows=len(ref),max_dp=float(delta),tol=R['tol_p'],agree=int(np.sum(pr.argmax(1)==np.argmax(R['p'],1))))
    print(rec);(O/'clm_check.json').write_text(json.dumps(rec))
    assert rec['agree']==len(ref) and delta<=R['tol_p']
    seq=ids(d.text)
    def get(i):return read([seq[j] for j in i])
 else:
    model,tok,cfg=ad.load(BASE,AT,device)
    seq=ad.encode(tok,d.text,151643,384);pairs=d[['a','b']].apply(lambda col:col.map(cfg['labels'].index)).values
    def get(i):return model.score([seq[j] for j in i],pairs[i])
 sizes=np.array(list(map(len,seq)));order=np.lexsort((sizes,d.part.values=='reserve'))
 out=np.zeros((len(d),54 if mode=='clm' else 2))
 for j in range(0,len(order),4):
    i=order[j:j+4];f=folder/f'{j}.npy'
    if not f.exists():
        tmp=f.with_suffix('.tmp.npy');np.save(tmp,get(i));tmp.replace(f)
    out[i]=np.load(f)
    if j%20==0:print(j,len(d),round(time.time()-t,2))
    if j+4==len(order) or j+4>len(order) or (d.part.iloc[i]=='replay').any() and d.part.iloc[order[j+4]]=='reserve':
        ii=order[:j+4];v=out[ii];predict=cm.head_proba(v,H) if mode=='clm' else v
        np.savez(P/f'{key}-live.npz',ids=d.index.to_numpy(str)[ii],features=v,p=predict,length=sizes[ii],pairs=d[['a','b']].to_numpy(str)[ii],tag=tag)
 print(mode,'done',time.time()-t)
if __name__=='__main__':run(sys.argv[1])
