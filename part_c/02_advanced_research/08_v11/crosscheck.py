from learning import *
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
from scipy.special import logsumexp
def get_bank():
    raw=[]
    for tag in ['q38r4','q14_seth','q14_gfl','q25_v5e2','q8_mix','q38_mix']:
        d=np.load(next(P.glob('data/*-code/oof__'+tag+'__*.npz')))
        assert len(set(d['ids']))==len(s.y) and set(d['ids'])==set(s.data.id)
        mat=pd.DataFrame(d['lp'],index=d['ids'],columns=d['labels']).loc[s.data.id,s.labels].values
        raw.append(mat)
    return np.stack(raw,1)
def pb():
    a=pd.read_parquet(next(P.glob('data/*-code/pb_train_int4_d9.parquet'))).set_index('id').loc[s.data.id]
    return a.drop(columns=[k for k in a if k.endswith((':bpc',':tok_per_char'))])
def glmpair():
    s.setup();t0=time.time();x=pb()
    raw=get_bank()
    baselines={'27Bproxy':softmax(raw[:,0],1),'six':softmax(raw.mean(1),1),'R07':cached('R07')}
    bases=np.load(P/'folds0/pred.npz')
    for name in ['calD','old','A']:baselines[name]=bases[name]
    cols=groups(s.labels)['GLM'];z={'joint':x.values,'int4':x.filter(regex='^glm53:').values,'flash':x.filter(regex='^flash:').values}
    rows=[];full={}
    for tag,X in z.items():
        allz=np.zeros((len(X),18))
        for k,(t,v) in enumerate(s.split):
            model=fit(X[t],s.y[t],.05)
            allz[v]=apply(model,X[v])
        full[tag]=allz
        print(tag,score(s.y,allz))
        if tag=='joint':
            model=fit(X,s.y,.05);np.savez(P/'pairfull.npz',**model,columns=x.columns.to_numpy(str),labels=s.labels.astype(str))
        for name,base in baselines.items():
            q=base.copy();f=base.copy();alpha=[];gated=np.zeros(len(s.y),bool)
            for k,(t,v) in enumerate(s.split):
                inner=np.zeros((len(t),18))
                for a,b in GroupKFold(3).split(t,groups=s.groups[t]):
                    inner[b]=apply(fit(X[t[a]],s.y[t[a]],.05),X[t[b]])
                if name in ['A','old','calD']:
                    a=np.load(P/f'folds0/fits{k}.npz')['A']
                    if name=='A':pr=softmax(a[:,0]+.25*a[:,1]+.15*a[:,2],1)
                    else:
                        ix=[0 if name=='calD' else 4,1,2,3]
                        pr=softmax((a[:,ix]*weights(a[:,ix],s.y[t])[None,:,None]).sum(1),1)
                else:pr=base[t]
                mass,w=select(pr,s.y[t],inner,cols)
                use=gate(base[v],cols,mass)
                q[v]=rerank(base[v],cols,use,allz[v][use][:,cols],w)
                gated[v]=use
                alpha.append((float(mass),float(w)))
                # Broader family test allows GLM to exchange mass with other plausible contenders.
                choice=[]
                for j in [0,.25,.5,.75,1.,1.25]:
                    pt=pr.copy();ok=(pr[:,cols].sum(1)>.15)&(pr.max(1)<.975)
                    pt[ok]=softmax(log(pt[ok])+j*inner[ok],1)
                    choice.append((score(s.y[t],pt)-.0001*j,j))
                w2=max(choice)[1]
                ok=(base[v][:,cols].sum(1)>.15)&(base[v].max(1)<.975)
                f[v[ok]]=softmax(log(base[v[ok]])+w2*allz[v[ok]],1)
            for method,prob in [('specialist',q),('fullgate',f)]:
                old=base.argmax(1)==s.y;new=prob.argmax(1)==s.y
                rows.append([tag,name,method,score(s.y,base),score(s.y,prob),100*(score(s.y,prob)-score(s.y,base)),int((~old&new).sum()),int((old&~new).sum()),int(gated.sum()) if method=='specialist' else int(((base[:,cols].sum(1)>.15)&(base.max(1)<.975)).sum()),json.dumps(alpha) if method=='specialist' else ''])
                full[name+'_'+tag+'_'+method]=prob
    pd.DataFrame(rows,columns='signal base mode BA0 BA gain fixed hurt rows inner'.split()).to_csv(O/'likelihood.csv',index=False)
    np.savez(P/'likelihood.npz',**full,**baselines,ids=s.data.id.to_numpy(str),labels=s.labels.astype(str))
    print(time.time()-t0)
if __name__=='__main__':glmpair()
