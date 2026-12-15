"""V9 held-out prompt audit and controlled batch experiment. Local files only."""
from collections import defaultdict
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as ba, f1_score, precision_recall_fscore_support

from inputs import PUB, PRIV, inputs, require, validate_split, write
from curves import scale_train
from replay import history, OLD
from simulate_submission import cached_scores
from evaluate import paired
from evaluate_mac import compare_batch
from joint import votes
from relative_style import fit_style
from matching import match_scores
from v9 import fit_v9_views, transform_v9, v9_evidence, v9_match, predict_v9
from v8_check import contexts, SEEDS
from run_round import batches

HISTORIC=('V5','match','V8')
NEW=('Row','Word','V9','V9_family')
ALL=HISTORIC+NEW
CONTROL=(1,2,3,6)


def matched_batches(valid,per_prompt,seed):
    """Partition all validation rows once at a fixed batch size of 29 or 30."""
    if per_prompt not in CONTROL:
        raise ValueError('Unsupported number per prompt')
    rng=np.random.default_rng(seed)
    table=np.full((30,18),-1,int)
    require(valid.prompt_id.nunique()==30,'expected thirty held-out prompts')
    for row,(_,g) in enumerate(valid.groupby('prompt_id')):
        require(len(g) in (17,18),'unexpected prompt size')
        table[row,rng.permutation(18)[:len(g)]]=g.index
    for start in range(0,18,per_prompt):
        # The same shuffles of the 18 columns are reused across conditions.
        for q in rng.permutation(30).reshape(-1,30//per_prompt):
            idx=table[q,start:start+per_prompt].ravel()
            yield rng.permutation(idx[idx>=0])


def family_evidence(ds,x,t,v):
    """Within-family LR. Families are defined for every label before reading results."""
    families=np.array([s.split('-')[0] for s in ds.labels])
    out=np.ones((len(v),len(ds.labels)))
    for fam in np.unique(families):
        cols=np.flatnonzero(families==fam)
        if len(cols)<2:
            continue
        tr=t[np.isin(ds.y[t],cols)]
        train,test=[],[]
        for arr,weight in [(x,1.),(ds.blocks['122'],1.),(ds.blocks['R'],np.sqrt(122/768))]:
            a,b=scale_train(arr,tr,v)
            train.append(a*weight)
            test.append(b*weight)
        model=LogisticRegression(C=.01,solver='lbfgs',max_iter=1200).fit(np.column_stack(train),ds.y[tr])
        require(np.array_equal(model.classes_,cols),'missing family class')
        out[:,cols]=model.predict_proba(np.column_stack(test))
    return families,out


def rerank(prob,families,local):
    """Split the existing top-two mass equally between two conditional opinions."""
    best=np.argsort(-prob,axis=1,kind='stable')[:,:2]
    mask=families[best[:,0]]==families[best[:,1]]
    ii=np.flatnonzero(mask)[:,None]
    jj=best[mask]
    result=prob.copy()
    pair=prob[ii,jj]
    expert=local[ii,jj]
    result[ii,jj]=.5*(pair+pair.sum(1,keepdims=True)*expert/expert.sum(1,keepdims=True).clip(1e-15))
    return result


def evaluate_fold(ds,x,base,old,f):
    start=time.monotonic()
    valid=ds.d.loc[ds.d.fold==f]
    v=valid.index.to_numpy()
    t=np.flatnonzero(ds.d.fold!=f)
    validate_split(ds,t,v)
    inverse=np.full(len(ds.d),-1,dtype=int)
    inverse[v]=np.arange(len(v))
    models=fit_style(x[t],ds.d.model.to_numpy()[t],ds.groups[t],ds.labels)
    views=fit_v9_views(ds.text[t],ds.groups[t])
    vectors=transform_v9(views,ds.text[v])
    families,expert=family_evidence(ds,x,t,v)
    fit_s=time.monotonic()-start
    independent=match_scores(models,x[v],base[v],np.full(len(v),-1,dtype=int))
    records=defaultdict(list)
    summary=[]
    original={}
    def batch(case,seed,idx,which=None,legacy=True):
        j=inverse[idx]
        require((j>=0).all(),'held-out fold only')
        if which is None:
            which=np.arange(len(idx))
        word,char=(arr[j] for arr in vectors)
        first,inv,initial,agreed=v9_evidence(ds.text[idx],word,char,views[2],len(ds.labels))
        probs={'Row':independent[j]}
        for k,g in [('Word',initial),('V9',agreed)]:
            probs[k]=v9_match(models,x[idx],base[idx],first,inv,g)
        probs['V9_family']=rerank(probs['V9'],families,expert[j])
        if legacy:
            replay=compare_batch(models,x[idx],base[idx],ds.text[idx].tolist())
            probs.update({k:replay[k] for k in HISTORIC})
        for k,p in probs.items():
            require((p>=0).all() and np.allclose(p.sum(axis=1),1),'bad probability '+k)
        if case=='full':
            original.update(probs)
            for k in HISTORIC:
                require(np.array_equal(ds.labels[probs[k].argmax(1)],old[k].iloc[idx]),'legacy replay '+k)
            reverse=predict_v9(models,x[idx[::-1]],base[idx[::-1]],ds.text[idx[::-1]],views)
            np.testing.assert_allclose(reverse[::-1],probs['V9'],atol=1e-9)
        # Truth is used only here, after prediction, to audit the accepted clusters.
        def mixed(groups):
            wrong=np.zeros(len(groups),bool)
            truth=ds.groups[idx[first]]
            for code in np.unique(groups[groups>=0]):
                hit=groups==code
                if len(np.unique(truth[hit]))>1:
                    wrong[hit]=True
            return wrong[inv[which]]
        selected=idx[which]
        rec=pd.DataFrame(dict(row=selected,word_group=initial[inv[which]]>=0,
            accepted=agreed[inv[which]]>=0,wrong_word=mixed(initial),wrong_group=mixed(agreed),
            **{k:p[which].argmax(1) for k,p in probs.items()}))
        records[case,seed].append(rec)

    for name,seed,df in batches(valid,ds.labels):
        batch(name,seed,df.index.to_numpy())
    for seed in SEEDS:
        for n in CONTROL:
            for idx in matched_batches(valid,n,seed+f*100+20000):
                batch('fixed_'+str(n),seed,idx)
        for name,idx,which in contexts(valid,seed+f*100):
            if name.startswith('copy_'):
                # Reuse replayed V5/match/V8 scores for these exact batches.
                batch(name,seed,idx,which,legacy=False)
    for (case,seed),parts in records.items():
        block=pd.concat(parts,ignore_index=True)
        require(block.row.is_unique,'duplicate graded rows')
        if case.startswith('fixed_'):
            require(len(parts)==18 and set(block.row)==set(v),'matched batches lost rows')
        metrics=score(ds,block)
        summary.append(dict(case=case,seed=seed,fold=f,**metrics))
    print(f'fold {f} complete  cutoff={views[2]:.5f}  elapsed={time.monotonic()-start:.1f}s',flush=True)
    return records,summary,original,dict(fold=f,char_threshold=views[2],setup_s=fit_s,elapsed_s=time.monotonic()-start)


def score(ds,block):
    y=ds.y[block.row]
    require(len(set(y))==18,'all labels required')
    out={k:ba(y,block[k]) for k in ALL if k in block}
    for k in ['word_group','accepted','wrong_word','wrong_group']:
        out[k]=block[k].mean()
    a=block.V9.to_numpy()==y
    b=block.V9_family.to_numpy()==y
    return dict(rows=len(y),family_rescued=int((~a & b).sum()),family_lost=int((a & ~b).sum()),**out)


def save(ds,runs,folds,original,times):
    baseline=pd.read_csv(PUB/'v8_context_runs.csv').set_index(['case','seed'])
    pooled=[]
    for (case,seed),parts in runs.items():
        block=pd.concat(parts,ignore_index=True)
        require(block.row.is_unique,'multiple scores per held-out row')
        row=score(ds,block)
        if case.startswith('copy_'):
            reference=baseline.loc[(case,seed)]
            require(row['rows']==reference.n_scored,'copy count')
            row.update({k:reference[k] for k in HISTORIC})
        pooled.append(dict(case=case,seed=seed,**row))
    table=pd.DataFrame(pooled)
    require(len(table)==56,'pooled case count')
    for k in ['Word','V8','V9','V9_family','match']:
        table[k+'_vs_V5_pp']=100*(table[k]-table.V5)
    table['V9_vs_Word_pp']=100*(table.V9-table.Word)
    table['family_effect_pp']=100*(table.V9_family-table.V9)
    report=table.drop(columns='seed').groupby('case',sort=False).mean()
    report['seeds']=table.groupby('case').size()
    report['wins_vs_V5']=table.V9.gt(table.V5).groupby(table.case).sum()
    fold=pd.DataFrame(folds)
    # Validate identical legacy splits before using the old label-only controls.
    ref=pd.read_csv(OLD/'folds.csv')
    check=fold.merge(ref,on=['case','seed','fold'],validate='one_to_one',suffixes=('','_old'))
    require(len(check)==80,'historical stress coverage')
    for k in HISTORIC:
        np.testing.assert_allclose(check[k],check[k+'_old'],atol=1e-8)
    write(pd.DataFrame(times),PUB/'v9_timing.csv')
    write(table,PUB/'v9_runs.csv')
    write(report,PUB/'v9_summary.csv',True)
    write(fold,PUB/'v9_folds.csv')
    pred=pd.DataFrame({k:ds.labels[p.argmax(axis=1)] for k,p in original.items()})
    np.savez_compressed(PRIV/'v9_oof.npz',ids=ds.d.id.to_numpy(str),labels=ds.labels.astype(str),**original)
    write(pd.concat([ds.d[['id','fold','prompt_id','model']],pred],axis=1),PRIV/'v9_predictions.csv')
    pairs=[('V5','match'),('V5','Word'),('V5','V9'),('V8','V9'),('Word','V9'),
           ('V9','V9_family'),('V5','V9_family'),('match','V9')]
    bootstrap=paired(ds.d,pred,pairs)
    ok=pred.eq(ds.d.model,axis=0)
    bootstrap['rescued']=[(~ok[a]&ok[b]).sum() for a,b in pairs]
    bootstrap['lost']=[(ok[a]&~ok[b]).sum() for a,b in pairs]
    write(bootstrap,PUB/'v9_paired.csv')
    models,classes=[],[]
    for k in ALL:
        per=fold.loc[fold.case=='full'].sort_values('fold')[k]
        models.append(dict(model=k,mean_ba=per.mean(),sd=per.std(),pooled=ba(ds.d.model,pred[k]),
            macro_f1=f1_score(ds.d.model,pred[k],average='macro'),
            **{f'fold_{i}':v for i,v in enumerate(per)}))
        pre,rec,f1,n=precision_recall_fscore_support(ds.d.model,pred[k],labels=ds.labels,zero_division=0)
        classes.append(pd.DataFrame(dict(model=k,label=ds.labels,precision=pre,recall=rec,f1=f1,n=n)))
    write(pd.DataFrame(models),PUB/'v9_models.csv')
    write(pd.concat(classes),PUB/'v9_per_class.csv')
    print(report[['V5','match','V8','Word','V9','V9_family','wrong_group']].round(5))
    print(bootstrap.round(5).to_string(index=False))


def run():
    ds=inputs()
    ids,labels,p3,margins,x=cached_scores('v5')
    require(ids.equals(pd.Index(ds.d.id)) and np.array_equal(labels,ds.labels),'id or label order')
    base=votes(p3,margins)['blend']
    old=history(ds)
    runs=defaultdict(list)
    folds,times=[],[]
    original={k:np.full_like(p3,np.nan,dtype=float) for k in ALL}
    for f in range(5):
        out,rows,p,timing=evaluate_fold(ds,x,base,old,f)
        for key,parts in out.items():
            runs[key].extend(parts)
        for key,q in p.items():
            original[key][ds.d.fold.to_numpy()==f]=q
        folds.extend(rows)
        times.append(timing)
    require(all(np.isfinite(q).all() for q in original.values()),'OOF coverage')
    save(ds,runs,folds,original,times)


if __name__=='__main__':
    run()
