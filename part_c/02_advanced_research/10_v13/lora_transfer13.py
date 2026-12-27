"""Keep each batch's groups and folds fixed across supervised pretraining controls."""
import lora_eval13 as ev
from common13 import *
from scipy.special import softmax
def run():
    ev.ds.init();f=pd.read_parquet(P/'reader-external.parquet')
    r=np.load(P/'reader-transfer.npz')
    assert r['text_sha']==sha(P/'reader-external.parquet')
    n=len(f);s=r['seq'];g=r['g'];sizes=r['sizes'];j=s[n:]
    assert n==22746 and np.array_equal(s[:n],np.arange(n)) and (sizes[:n]==1).all()
    assert len(set(j))==len(j) and (g[j]>=0).all()
    groups=[tuple(map(int,z)) for z in np.split(s,np.cumsum(sizes)[:-1])]
    assert all(len(set(g[list(k)]))==1 for k in groups)
    out={};rows=[]
    for label,folder in [('basic','lora13'),('adapt','upstream13')]:
        ev.root=P/folder
        z=ev.predict(groups,f.text.values,[-1]*len(groups),'transfer')
        base=softmax(z[:n].astype(float),1)
        both=base.copy();both[j]=softmax(z[n:].astype(float),1)
        for name,raw in [('solo',base),('joint',both)]:
            key=label+'_'+name
            out[key+'_pre']=raw;out[key]=np.empty_like(raw)
            for ix in f.groupby('batch').indices.values():out[key][ix]=fusion.blend_batch(raw[ix],g[ix])
    y=f.model.map(list(ev.ds.l).index).values
    for tag,ix in f.groupby('source').indices.items():
        for stage in ['_pre','']:
            for a,b in [('basic_solo','adapt_solo'),('basic_joint','adapt_joint'),('basic_solo','basic_joint'),('adapt_solo','adapt_joint')]:
                rows.append([tag,a+stage,b+stage,*metrics(out[a+stage][ix],out[b+stage][ix],y[ix],f.topic.values[ix])])
    np.savez_compressed(P/'lora-transfer.npz',labels=ev.ds.l,**out)
    print(save('lora-transfer',rows,'source control method '+met).round(4).to_string(index=False))
if __name__=='__main__':run()
