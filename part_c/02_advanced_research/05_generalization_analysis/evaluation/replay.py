"""Separate historical V8 replay from new models with train-fitted IDF."""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import LAB, PRIV, PUB, align, inputs, require, write, validate_split
from distribution import features
from simulate_submission import cached_scores
from joint import scale, votes
from relative_style import fit_style, reliable_groups
from matching import dual_match, match_scores, match_probabilities
from run_round import batches

OLD=LAB/'local/mac_results/both_7b'


def cluster(x):
    if x.shape[0]<2:
        return np.full(x.shape[0],-1,dtype=int)
    d=(1-(x@x.T).toarray()).clip(0,2)
    groups=fcluster(linkage(squareform(d,checks=False),method='average'),t=.90,criterion='distance')
    return reliable_groups(x,groups,18)


def history(ds):
    df=align(pd.read_csv(OLD/'predictions.csv',dtype={'id':str}),ds.d.id).reset_index(drop=True)
    require(np.array_equal(df.fold,ds.d.fold) and np.array_equal(df.model,ds.d.model),'old prediction mismatch')
    return df


def main():
    ds=inputs()
    features(ds)
    old=history(ds)
    start=perf_counter()
    ids,labels,p3,margins,x=cached_scores('v5')
    require(ids.equals(pd.Index(ds.d.id)) and np.array_equal(labels,ds.labels)
            and np.allclose(p3,ds.p3),'S3 order')
    base=votes(p3,margins)['blend']
    setup=perf_counter()-start
    z=np.column_stack((x,ds.blocks['new']))
    with np.load(PRIV/'extended_oof.npz') as pack:
        require(np.array_equal(pack['ids'],ids) and np.array_equal(pack['labels'],labels),'Rq order')
        rq=pack['Rq']
    outputs={key:np.full_like(rq,np.nan) for key in ['V8','Row','Row_tokens','H','H_tokens','Rq_match']}
    hashed=HashingVectorizer(n_features=2**18,alternate_sign=False,norm=None,stop_words='english')
    stats,times=[],[]
    for f,valid in ds.d.groupby('fold'):
        tr=ds.d[ds.d.fold!=f]
        t,v=tr.index.to_numpy(),valid.index.to_numpy()
        validate_split(ds,t,v)
        def train(arr):
            start=perf_counter()
            pair=fit_style(arr[t],tr.model.to_numpy(),tr.prompt_id.to_numpy(),labels)
            return pair,perf_counter()-start
        m,fit=train(x)
        mt,fit_tok=train(z)
        def measure(key,training,fn,extra=0):
            start=perf_counter()
            p=fn()
            cost=perf_counter()-start
            times.append(dict(model=key,fold=f,fit_s=training,predict_s=cost+extra,setup_s=setup))
            outputs[key][v]=p
        # Historical transductive TF-IDF for replay ONLY. No derived groups or predictions
        # from this call enter any new estimator or decision rule.
        measure('V8',fit,lambda:dual_match(m,x[v],base[v],valid.text.tolist()))
        require(np.array_equal(labels[outputs['V8'][v].argmax(1)],old.V8.iloc[v]),'V8 replay mismatch')
        blank=np.full(len(v),-1,dtype=int)
        measure('Row',fit,lambda:match_scores(m,x[v],base[v],blank))
        measure('Row_tokens',fit_tok,lambda:match_scores(mt,z[v],base[v],blank))
        start=perf_counter()
        idf=TfidfTransformer(sublinear_tf=True).fit(hashed.transform(ds.text[t]))
        fit_idf=perf_counter()-start
        for case,seed,batch in batches(valid,labels):
            idx=batch.index.to_numpy()
            require(set(batch.model)==set(labels),'stress case missing a class')
            start=perf_counter()
            g=cluster(idf.transform(hashed.transform(ds.text[idx])))
            group_time=perf_counter()-start
            row=dict(fold=f,case=case,seed=seed,rows=len(idx),group_share=(g>=0).mean())
            for name in ['Row','Row_tokens','Rq']:
                p=rq if name=='Rq' else outputs[name]
                row[name]=ba(ds.y[idx],p[idx].argmax(1))
            for name,training,fn in [
                ('H',fit,lambda:match_scores(m,x[idx],base[idx],g)),
                ('H_tokens',fit_tok,lambda:match_scores(mt,z[idx],base[idx],g)),
                ('Rq_match',0,lambda:match_probabilities(scale(np.log(rq[idx].clip(1e-12))),g))]:
                if case=='full':
                    require(np.array_equal(idx,v),'batch order')
                    measure(name,training+fit_idf,fn,group_time)
                    p=outputs[name][v]
                else:
                    p=fn()
                row[name]=ba(ds.y[idx],p.argmax(1))
            # Same sampled rows, evaluated using frozen predictions from the complete
            # batch. This separates sample composition from changing the context.
            for name in ['V8','H','Rq_match']:
                row[name+'_fixed_subset']=ba(ds.y[idx],outputs[name][idx].argmax(1))
            if case=='full':
                rev=idx[::-1]
                g2=cluster(idf.transform(hashed.transform(ds.text[rev])))
                other=match_scores(m,x[rev],base[rev],g2)
                require(np.array_equal(other[::-1].argmax(1),outputs['H'][idx].argmax(1)),'H order')
                alt=match_probabilities(scale(np.log(rq[rev].clip(1e-12))),g2)
                require(np.array_equal(alt[::-1].argmax(1),outputs['Rq_match'][idx].argmax(1)),'Rq match order')
            stats.append(row)
        print('Matched all historical V8 labels in fold',f,flush=True)
    for key,p in outputs.items():
        require(np.isfinite(p).all() and np.allclose(p.sum(axis=1),1),'bad probabilities '+key)
    np.savez_compressed(PRIV/'replay_oof.npz',ids=ds.d.id.to_numpy(str),labels=labels.astype(str),**outputs)
    write(pd.DataFrame(times),PUB/'replay_times.csv')
    stress=pd.DataFrame(stats).merge(pd.read_csv(OLD/'folds.csv')[['case','fold','seed','rows','V5','V8','V8_both_sizes']],
                                    on=['case','fold','seed','rows'],validate='1:1')
    require(len(stress)==80,'stress batch mismatch')
    full=stress.loc[stress.case=='full'].sort_values('fold')
    np.testing.assert_allclose(full.V8,[ba(ds.y[g.index],outputs['V8'][g.index].argmax(1))
                                        for _,g in ds.d.groupby('fold')],atol=1e-8)
    write(stress,PUB/'stress.csv')
    means=stress.drop(columns=['seed']).groupby(['case','fold']).mean().groupby('case').mean()
    write(means,PUB/'stress_summary.csv',True)
    print(means.T.round(5))


if __name__=='__main__':
    main()
