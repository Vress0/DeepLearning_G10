from learning import *
from sampling import MODES
def compare(folder="panels",prefix="",contrasts=None):
    s.setup()
    _,topic=np.unique(s.groups,return_inverse=True)
    rng=np.random.default_rng(1108)
    bootstrap=rng.multinomial(150,np.ones(150)/150,size=3000).astype(float)
    results=[];pairs=[];conf=[];direction=[];coverage=[];spread=[];classes=[]
    for mode in MODES:
        samples=[];ideal=[]
        for i in range(30):
            with np.load(P/folder/f'{mode}{i}.npz') as d:
                ix=d['ix'];guess=d['pred'];g=d['group'];y=s.y[ix]
                methods=list(d['names'])
                assert len(set(y))==18 and len(set(ix))==len(ix)
                correct=(y[:,None]==guess)
                count=np.bincount(y)
                scores=(correct/count[y,None]).sum(0)/18
                spread.extend((mode,int(d['seed']),method,v) for method,v in zip(methods,scores))
                samples.append((ix,guess,scores))
                same=np.triu(topic[ix,None]==topic[ix],1)
                chosen=np.triu((g[:,None]==g)&(g>=0),1)
                coverage.append([mode,i,int(d['seed']),len(ix),int(d['retry']),int(count.min()),sum(g>=0),d['accepted'].sum(),(chosen&same).sum(),(chosen&~same).sum(),same.sum(),d['times'].sum()])
        ix=np.concatenate([a[0] for a in samples]);pr=np.vstack([a[1] for a in samples]);y=s.y[ix]
        correct=(y[:,None]==pr)
        byseed=np.array([a[2] for a in samples])
        count=np.bincount(topic[ix]*18+y,minlength=2700).reshape(150,18)
        hits=np.zeros((150,18,len(methods)))
        np.add.at(hits,(topic[ix],y),correct)
        denominator=bootstrap@count
        keep=(denominator>0).all(1)
        assert keep.sum()>2900
        # One draw per prompt shared across all seeds, variants and classes.
        boot=np.zeros((keep.sum(),len(methods)))
        for c in range(18):boot+=(bootstrap[keep]@hits[:,c])/denominator[keep,c,None]/18
        recall=hits.sum(0)/count.sum(0)[:,None]
        overall=recall.mean(0)
        fscore=[]
        for fi in range(5):
            a=s.fold[ix]==fi
            den=np.bincount(y[a],minlength=18);assert np.min(den)>0
            fscore.append((correct[a]/den[y[a],None]).sum(0)/18)
        fscore=np.vstack(fscore)
        for j,n in enumerate(methods):
            results.append([mode,n,byseed[:,j].mean(),byseed[:,j].std(ddof=1),byseed[:,j].min(),byseed[:,j].max(),overall[j],*fscore[:,j]])
            classes.extend((mode,n,s.labels[c],recall[c,j]) for c in range(18))
            cm=confusion_matrix(y,pr[:,j],labels=np.arange(18))
            conf.extend([mode,n,s.labels[c],*cm[c]] for c in range(18))
        controls=[('cal','calD'),('A','fixedD'),('A','mix20'),('A','calD'),('A','cal'),('W20','W16'),('W20-strict','W16-strict'),('calD-soft','expertGLM-soft'),('calD','expertGLM-soft'),('cal-soft','calD-soft')]
        controls += [('calD',k) for k in methods if '-' not in k and k!='calD']
        controls += [(k.split('-')[0],k) for k in methods if '-' in k]
        if contrasts is not None:controls=contrasts
        for a,b in dict.fromkeys(controls):
            m,n=methods.index(a),methods.index(b)
            lo,hi=np.percentile(100*(boot[:,n]-boot[:,m]),[2.5,97.5])
            fixed=(~correct[:,m]&correct[:,n]).sum();hurt=(correct[:,m]&~correct[:,n]).sum()
            pairs.append([mode,a,b,100*(overall[n]-overall[m]),lo,hi,100*(byseed[:,n]-byseed[:,m]).mean(),fixed/30,hurt/30,*((fscore[:,n]-fscore[:,m])*100)])
        print(mode,len(ix),len(methods))
    fs=[f'fold{i}' for i in range(5)]
    def save(rows,name,cols):pd.DataFrame(rows,columns=cols).to_csv(O/(prefix+name+'.csv'),index=False,float_format='%.8g')
    save(results,'scenarios',['scenario','method','mean_BA','composition_sd','min','max','pooled_BA',*fs])
    save(pairs,'paired',['scenario','control','method','pooled_delta_pp','lo95','hi95','mean_seed_delta_pp','fixed_per_batch','hurt_per_batch',*fs])
    save(classes,'recall',['scenario','method','label','recall'])
    save(conf,'confusion',['scenario','method','label',*s.labels])
    save(spread,'seeds',['scenario','seed','method','BA'])
    save(coverage,'coverage',['scenario','rep','seed','rows','resamples','min_class','matched','paired','tp','fp','true_pairs','seconds'])
if __name__=='__main__':compare()
