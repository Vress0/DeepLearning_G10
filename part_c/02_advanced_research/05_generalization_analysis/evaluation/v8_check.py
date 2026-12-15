"""Local replay only. Compare the existing four postprocessors, without parameter search."""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import PRIV, PUB, COLS, align, inputs, require, validate_split, write
from evaluate_mac import compare_batch
from joint import votes, infer_groups
from relative_style import fit_style, content_vectors, reliable_groups
from v7 import cluster_v7
from replay import history
from simulate_submission import cached_scores

VARIANTS = ('V5','V7','match','V8')
SEEDS = (510,511,512,513,514)


def singletons(valid,seed):
    """Each article appears once. No two rows in any given batch share a prompt."""
    rng=np.random.default_rng(seed)
    buckets=[[] for _ in range(18)]
    for _,g in valid.groupby('prompt_id'):
        for j,i in zip(rng.permutation(18),g.index):
            buckets[j].append(i)
    for group in buckets:
        require(valid.loc[group,'prompt_id'].is_unique,'prompt overlap in singleton test')
        yield rng.permutation(group)


def contexts(valid,seed):
    # True prompt IDs are used here only to construct simulated batches.
    rng=np.random.default_rng(seed)
    ordered=np.stack([rng.permutation(g.index.to_numpy())[:16]
                      for _,g in valid.groupby('prompt_id')])
    for n in (1,2,3,5,9):
        ids=ordered[:,:n].ravel()
        yield f'cap_{n}',ids,np.arange(len(ids))
    # Same 8 scored articles per prompt, same 16 visible slots, same order.
    perm=rng.permutation(ordered.size)
    scored=np.argsort(perm)[np.arange(ordered.size).reshape(-1,16)[:,:8].ravel()]
    for copies in (0,2,4,8):
        batch=ordered.copy()
        batch[:,8:8+copies]=ordered[:,:copies]
        ids=batch.ravel()[perm]
        require(np.array_equal(ids[scored],ordered[:,:8].ravel()),'anchor drift')
        yield f'copy_{copies}',ids,scored


def statistics(y,guesses):
    require(len(np.unique(y))==18,'pooled stress test lacks a class')
    scores={k:ba(y,guesses[k]) for k in VARIANTS}
    a,b=guesses['V5']==y,guesses['V8']==y
    return dict(n_scored=len(y),**scores,
        dual_only_pp=100*(scores['V7']-scores['V5']),
        match_only_pp=100*(scores['match']-scores['V5']),
        dual_after_match_pp=100*(scores['V8']-scores['match']),
        delta_pp=100*(scores['V8']-scores['V5']),
        corrected=int((~a & b).sum()),lost=int((a & ~b).sum()))


def run():
    ds=inputs()
    old=history(ds)
    ids,labels,p3,margins,x=cached_scores('v5')
    require(ids.equals(pd.Index(ds.d.id)) and np.array_equal(labels,ds.labels),'OOF order')
    np.testing.assert_allclose(x[:,-6:],ds.blocks['q'])
    local=align(pd.read_csv(PRIV/'token_controls.csv',dtype={'id':str}),ds.d.id)[COLS].to_numpy()
    x_local=np.column_stack((x[:,:-6],local))
    base=votes(p3,margins)['blend']
    batches=defaultdict(list)
    grouped=defaultdict(list)
    for f,valid in ds.d.groupby('fold'):
        t=np.flatnonzero(ds.d.fold!=f)
        v=valid.index.to_numpy()
        validate_split(ds,t,v)
        def train(matrix):
            return fit_style(matrix[t],ds.d.model.to_numpy()[t],ds.groups[t],labels)
        models=train(x)

        def score(name,seed,idx,which,fit=models,matrix=x):
            output=compare_batch(fit,matrix[idx],base[idx],ds.text[idx].tolist())
            pred={k:labels[output[k][which].argmax(1)] for k in VARIANTS}
            if name=='original':
                for k in VARIANTS:
                    require(np.array_equal(pred[k],old[k].iloc[v]),'historical replay '+k)
            batches[name,seed].append(pd.DataFrame(dict(row=idx[which],**pred)))

        score('original',0,v,np.arange(len(v)))
        score('mps_control',0,v,np.arange(len(v)),train(x_local),x_local)
        for seed in SEEDS:
            for name,idx,which in contexts(valid,seed+f*100):
                score(name,seed,idx,which)
            for idx in singletons(valid,seed+f*100+10000):
                score('singleton_all',seed,idx,np.arange(len(idx)))
                texts=ds.text[idx].tolist()
                g1=reliable_groups(content_vectors(texts),infer_groups(texts),len(labels))
                g2=cluster_v7(texts)
                grouped[seed].append(np.stack([g1>=0,g2>=0],axis=1))
        print('Replayed fold',f,flush=True)

    rows=[]
    for (name,seed),parts in batches.items():
        df=pd.concat(parts,ignore_index=True)
        expected_batches=5*18 if name=='singleton_all' else 5
        require(len(parts)==expected_batches and df.row.is_unique,'invalid pooled sample '+name)
        y=ds.d.model.to_numpy()[df.row]
        if name=='singleton_all':
            require(len(y)==len(ds.d),'incomplete partition')
        rows.append(dict(case=name,seed=seed,**statistics(y,df)))
    tab=pd.DataFrame(rows)
    require(len(tab)==52,'missing scenario')
    shares=pd.DataFrame([dict(seed=k,old_false_group_share=a,new_false_group_share=b)
                         for k in SEEDS for a,b in [np.vstack(grouped[k]).mean(0)]])
    write(shares,PUB/'v8_singletons.csv')
    result=tab.drop(columns='seed').groupby('case',sort=False).mean()
    result['seeds']=tab.groupby('case').size()
    result['V8_wins']=tab.delta_pp.gt(0).groupby(tab.case).sum()
    result['worst_delta_pp']=tab.groupby('case').delta_pp.min()
    result['best_delta_pp']=tab.groupby('case').delta_pp.max()
    write(tab,PUB/'v8_context_runs.csv')
    write(result,PUB/'v8_context_summary.csv',True)
    print(result[['V5','V7','match','V8','delta_pp','V8_wins']].round(5))


if __name__=='__main__':
    run()
