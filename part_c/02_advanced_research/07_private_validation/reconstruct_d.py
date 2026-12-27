"""D 5.4 reconstruction in a separate directory using the team's actual fitting utilities."""
import sys,time,hashlib
import numpy as np,pandas as pd
import study as s
from round2 import cached
from compare_oof import load_d_nested
D=s.ROOT.parents[2]/'partD'
sys.path.insert(0,str(D/'src/phase5'))
import run_phase5_4_nested_probability_fusion as d
from sklearn.model_selection import StratifiedGroupKFold
base=s.P/'backbones/deberta-v3-small'

def init():
    global folder
    s.setup()
    data=pd.read_csv(D/'train.csv',dtype=str)
    assert np.array_equal(data[['id','model','prompt_id','text']],s.data[['id','model','prompt_id','text']])
    rev=hashlib.sha256((s.fingerprint+s.sha(d.__file__)+s.sha(__file__)).encode()).hexdigest()[:14]
    folder=s.P/'D_rebuilt'/rev;folder.mkdir(exist_ok=True,parents=True)
def embed():
    import torch,json
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(3)
    dest=folder/'matrix.npy'
    if dest.exists():return np.load(dest)
    info=json.loads((base/'info.json').read_text())
    assert s.sha(base/'pytorch_model.bin')==next(f['lfs']['sha256'] for f in info['siblings'] if f['rfilename']=='pytorch_model.bin')
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,use_fast=False)
    device='mps' if torch.backends.mps.is_available() and '--cpu' not in sys.argv else 'cpu'
    net=AutoModel.from_pretrained(base,local_files_only=True,weights_only=True,dtype=torch.float32).eval().to(device)
    order=np.argsort(list(map(len,s.txt)),kind='stable');rows=[]
    with torch.inference_mode():
        for j in range(0,len(order),10):
            ix=order[j:j+10]
            x=tok(s.txt[ix].tolist(),return_tensors='pt',max_length=384,truncation=True,padding=True).to(device)
            m=x.attention_mask[:,:,None]
            y=net(**x).last_hidden_state
            rows.append(((y*m).sum(1)/m.sum(1)).cpu().numpy())
            if j%300==0:print('D',device,j,flush=True)
    z=np.concatenate(rows)[np.argsort(order)]
    assert z.shape==(len(s.data),768) and np.isfinite(z).all()
    np.save(dest,z)
    return z

def perform(sparse):
    name='tfidf' if sparse else 'deberta'
    clock=time.monotonic()
    if not sparse:x=embed()
    def infer(t,v,id):
        assert not set(s.groups[t])&set(s.groups[v])
        f=folder/f'{name}-{id}.npz'
        if f.exists():
            with np.load(f) as q:
                assert np.array_equal(q['train'],t) and np.array_equal(q['valid'],v)
                return q['p']
        if sparse:tr,va,*_=d.vectorize_sparse(s.data.text,t,v)
        else:tr,va=x[t],x[v]
        prob,details=d.fit_predict_probabilities(tr,s.y[t],va,d.TFIDF_C if sparse else d.DEBERTA_C,s.labels,id)
        assert not details['convergence_warning'] and not details['missing_training_classes']
        tmp=f.with_suffix('.partial')
        with tmp.open('wb') as file:np.savez_compressed(file,train=t,valid=v,p=prob,seconds=details['fit_seconds'])
        tmp.replace(f)
        print(name,id,details['n_iter'],round(time.monotonic()-clock,1),flush=True)
        return prob
    for k,(t,v) in enumerate(s.split,1):
        infer(t,v,str(k))
        cv=StratifiedGroupKFold(4,shuffle=True,random_state=42+k)
        for j,(a,b) in enumerate(cv.split(t,s.y[t],s.groups[t]),1):infer(t[a],t[b],f'{k}-{j}')
    (folder/(name+'.time')).write_text(str(time.monotonic()-clock))

def combine():
    selected=[];ab=np.zeros((2,len(s.y),18));weights=np.zeros(len(s.y))
    names=['deberta','tfidf']
    def load(i,id):return np.load(folder/f'{names[i]}-{id}.npz')
    for k,(t,v) in enumerate(s.split,1):
        inner=np.zeros((2,len(t),18));ix=np.zeros(len(t),int)
        cv=StratifiedGroupKFold(4,shuffle=True,random_state=42+k)
        for j,(a,b) in enumerate(cv.split(t,s.y[t],s.groups[t]),1):
            for i in range(2):
                with load(i,f'{k}-{j}') as z:
                    assert np.array_equal(z['train'],t[a]) and np.array_equal(z['valid'],t[b])
                    inner[i,b]=z['p']
            assert not ix[b].any()
            ix[b]=j
        assert ix.min()>0
        grid,w,_=d.selection_metrics(s.y[t],inner[0],inner[1],ix,np.arange(len(s.labels)),k)
        selected.extend([dict(**r,selected=r['deberta_weight']==w) for r in grid])
        for i in range(2):
            with load(i,str(k)) as z:
                assert np.array_equal(z['train'],t) and np.array_equal(z['valid'],v)
                ab[i,v]=z['p']
        weights[v]=w
    pd.DataFrame(selected).to_csv(s.OUT/'D_selection.csv',index=False)
    path=folder/'outer_oof_probabilities.npz'
    p=weights[:,None]*ab[0]+(1-weights[:,None])*ab[1]
    np.savez_compressed(path,row_ids=s.data.id.to_numpy(str),class_order=s.labels,prompt_ids=s.groups.astype(str),outer_fold=s.fold+1,fusion_probabilities=p,selected_deberta_weight_per_row=weights,deberta_c2_probabilities=ab[0],tfidf_word_char_c4_probabilities=ab[1])
    np.testing.assert_allclose(load_d_nested(path,s.data,s.labels),p)
    for i,n in enumerate(names):s.record(f'J0{i}',n+' D rebuilt',lambda:ab[i],'C05','D reconstructed',params='384 C2 / word char C4',cost=float((folder/(n+'.time')).read_text()))
    s.record('J02','D 5.4 rebuilt',lambda:p,'J00','D reconstructed',params='4 inner weights by .1')
    for i,id in enumerate(['C00','N06','D23']):
        for j,w in enumerate([.05,.1,.2,.5]):
            s.record(f'J{i+1}{j}',id+' + D rebuilt '+str(w),lambda:(1-w)*cached(id)+w*p,id,'D fusion',params=str(w))
if __name__=='__main__':
    init()
    for task in sys.argv[1:]:
        if task in ('tfidf','deberta'):perform(task=='tfidf')
        if task=='combine':combine()
