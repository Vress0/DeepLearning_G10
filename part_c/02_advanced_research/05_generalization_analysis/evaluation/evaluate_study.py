"""Join probability caches, compare matched folds, profile errors and uncertainty."""
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba, confusion_matrix, f1_score, precision_recall_fscore_support
from inputs import PRIV,PUB,write,require,inputs,align
from curves import MEMBERS
from extended import INNER
from replay import history
from evaluate import paired

PAIRS=[
    ('E02','E03'),('E01','E04'),('E03','E06'),('E05','E06'),('E04','E06'),
    ('R94','E06'),('E07','E08'),('E03','E10'),('E10','E12'),('E03','StylePlus'),
    ('E06','RStylePlus'),('E06','E14'),('E06','Rq'),('Rq','Rq7'),('Rq','E14'),
    ('MPS6','MPS43'),('E10','E10_plus'),('E06','E15'),('E06','Nested'),('Rq','Nested'),
    ('S3','Rq'),('Rq','Rq_match'),('Row','Row_tokens'),('Row','H'),('H','H_tokens'),
    ('H','V8'),('V5','V8'),('V8','V8_both_sizes'),('S3','V8')
]


def complete_curves():
    base=pd.read_csv(PUB/'learning_runs.csv')
    plus=pd.read_csv(PUB/'extended_runs.csv')
    all_runs=pd.concat([base,plus],ignore_index=True)
    runs=all_runs[all_runs.model.isin(base.model.unique().tolist()+['E14','Rq'])]
    write(runs,PUB/'all_learning_runs.csv')
    cols=['train','valid','gap','macro_f1','rows','valid_rows','fit_s','prep_s','predict_s']
    levels=['model','prompts','fold']
    per=runs.groupby(levels)[cols].mean()
    write(per,PUB/'curve_folds.csv',True)
    summary=per.groupby(['model','prompts'])[cols].mean()
    summary['sd_folds']=per.valid.groupby(['model','prompts']).std()
    summary['mean_seed_sd']=runs.groupby(levels).valid.std().groupby(['model','prompts']).mean()
    write(summary,PUB/'curves_complete.csv',True)
    diff=100*(per.xs(120,level=1).valid-per.xs(96,level=1).valid).unstack()
    diff.columns=[f'fold_{i}_pp' for i in range(5)]
    diff['positive_folds']=(diff>0).sum(axis=1)
    diff['mean_pp']=diff.iloc[:,:5].mean(axis=1)
    diff['gain_12_120_pp']=100*(summary.xs(120,level=1).valid-summary.xs(12,level=1).valid)
    write(diff,PUB/'gains.csv',True)
    diag=pd.read_csv(PUB/'diagnostics.csv')
    grouped=diag.groupby(['split','model','fold'])[['valid','overlap']].mean()
    write(grouped.groupby(['split','model']).agg(mean=('valid','mean'),fold_sd=('valid','std'),
          overlap=('overlap','mean')),PUB/'split_summary.csv',True)
    return all_runs[all_runs.prompts==120].copy()


def timings(full):
    costs=['prep_s','fit_s','predict_s']
    weights=pd.read_csv(PUB/'nested_weights.csv')
    replay=pd.read_csv(PUB/'replay_times.csv')
    costs_df=full.groupby('model')[costs].sum()
    costs_df.loc['E15']+=costs_df.loc[MEMBERS].sum()
    costs_df.loc['Nested']=costs_df.loc[INNER].sum()+[0,weights.inner_fit_s.sum(),weights.predict_s.sum()]
    extra=replay.groupby('model')[['fit_s','predict_s']].sum()
    tab=pd.concat([costs_df,extra])
    tab.loc['Rq_match']=tab.loc['Rq_match'].fillna(0)+tab.loc['Rq']
    return tab


def load_predictions(ds):
    probs={'S3':ds.p3}
    for file in ['oof','extended_oof','replay_oof']:
        with np.load(PRIV/(file+'.npz')) as z:
            require(np.array_equal(z['ids'],ds.d.id) and np.array_equal(z['labels'],ds.labels),'cache mismatch')
            for k in z.files:
                if k in ['ids','labels']:
                    continue
                q=z[k]
                require(k not in probs and q.shape==(len(ds.y),18) and (q>=0).all()
                    and np.isfinite(q).all() and np.allclose(q.sum(1),1),'bad cache '+k)
                probs[k]=q
    pred=pd.DataFrame({k:ds.labels[p.argmax(1)] for k,p in probs.items()})
    old=history(ds)
    for k in old.columns.difference(['model','fold','V8']):
        require(set(old[k]).issubset(ds.labels),'unknown label')
        pred[k]=old[k]
    require((pred.V8==old.V8).all(),'historic V8')
    return probs,pred


def tables(ds,pred,full):
    cost=timings(full)
    rows,classes=[],[]
    for k in sorted(pred.columns):
        pooled=ba(ds.d.model,pred[k])
        fold=[ba(g.model,pred.loc[g.index,k]) for _,g in ds.d.groupby('fold')]
        family='row' if k in set(full.model)|{'Nested'} else 'batch' if k=='Rq_match' else 'reference'
        if k in ['H','H_tokens','Row','Row_tokens']:
            family='external'
        rows.append(dict(model=k,scope=family,mean_ba=np.mean(fold),sd=np.std(fold,ddof=1),pooled=pooled,
            macro_f1=f1_score(ds.d.model,pred[k],average='macro'),
            **{f'fold_{j}':v for j,v in enumerate(fold)}))
        pr,rc,f1,n=precision_recall_fscore_support(ds.d.model,pred[k],labels=ds.labels,zero_division=0)
        classes.append(pd.DataFrame(dict(model=k,label=ds.labels,precision=pr,recall=rc,f1=f1,n=n)))
    table=pd.DataFrame(rows).set_index('model').join(cost)
    table['base']=['E01' if scope=='row' else 'Rq' if scope=='batch' else
                   'S3' if k=='S3' else 'V5' for k,scope in table.scope.items()]
    baseline=table.loc[table.base,'mean_ba'].to_numpy()
    table['abs_pp']=(table.mean_ba-baseline)*100
    table['relative_pct']=100*(table.mean_ba/baseline-1)
    write(table,PUB/'models.csv',True)
    class_df=pd.concat(classes)
    write(class_df,PUB/'per_class.csv')
    recall=class_df.pivot(index='label',columns='model',values='recall')
    write(recall,PUB/'recall.csv',True)
    write(pd.DataFrame({b+' minus '+a:100*(recall[b]-recall[a]) for a,b in PAIRS}),PUB/'recall_delta_pp.csv',True)
    pairs=paired(ds.d,pred,PAIRS)
    correct=pred.eq(ds.d.model,axis=0)
    pairs['corrected']=[(~correct[a]&correct[b]).sum() for a,b in PAIRS]
    pairs['lost']=[(correct[a]&~correct[b]).sum() for a,b in PAIRS]
    write(pairs,PUB/'paired.csv')
    print(table[table.index.isin(['E06','E14','Rq','Nested','Rq_match','V8','H','H_tokens'])].iloc[:,:5])


def diversity(ds,pred,probs):
    rows=[]
    for a,b in combinations(['E03','E04','E05','E06','E07','E10','E12','E14','Rq','Nested','S3','V8'],2):
        x,y=pred[a]==ds.d.model,pred[b]==ds.d.model
        rows.append(dict(a=a,b=b,pred_agree=(pred[a]==pred[b]).mean(),
            prob_corr=np.corrcoef(probs[a].ravel(),probs[b].ravel())[0,1],error_corr=x.corr(y),
            both_wrong=(~x&~y).sum(),a_only=(x&~y).sum(),b_only=(~x&y).sum(),
            either_correct=(x|y).mean(),error_jaccard=(~x&~y).sum()/(~x|~y).sum()))
    write(pd.DataFrame(rows),PUB/'diversity.csv')


def family(label):
    return 'qwen' if label.startswith('qwen') else label.split('-')[0]


def errors(ds,pred,probs):
    lens=align(pd.read_csv(PRIV/'lengths.csv',dtype={'id':str}),ds.d.id).reset_index(drop=True)
    true=ds.d.model
    truth=true.map(family)
    lengths,by_prompt,by_family,high,pairs,summary=[],[],[],[],[],[]
    for k in ['V8','Rq','Rq_match','H','Nested','E06','S3']:
        guess=pred[k]
        mat=confusion_matrix(true,guess,labels=ds.labels)
        norm=mat/mat.sum(axis=1,keepdims=True)
        for what,values in [('count',mat),('recall',norm)]:
            write(pd.DataFrame(values,index=ds.labels,columns=ds.labels).rename_axis('actual'),
                  PUB/f'confusion_{k}_{what}.csv',True)
        for i,j in combinations(range(18),2):
            a,b=ds.labels[i],ds.labels[j]
            pairs.append(dict(model=k,a=a,b=b,ab=mat[i,j],ba=mat[j,i],total=mat[i,j]+mat[j,i],
                              same_family=family(a)==family(b)))
        frame=ds.d[['id','prompt_id','fold','model']].rename(columns={'model':'actual'}).copy()
        frame['classifier']=k
        frame['guess']=guess
        frame['ok']=guess==true
        frame['same']=guess.map(family)==truth
        frame['confidence']=probs[k].max(1)
        frame['high']=frame.confidence>=.8
        high.append(frame[frame.high & ~frame.ok])
        summary.append(dict(model=k,accuracy=frame.ok.mean(),family_acc=frame.same.mean(),
            same_family_errors=(~frame.ok&frame.same).sum(),other_family_errors=(~frame.same).sum(),
            high_total=frame.high.sum(),high_errors=(frame.high & ~frame.ok).sum()))
        by_family.append(frame.groupby(truth).agg(n=('ok','size'),exact=('ok','mean'),correct_family=('same','mean'))
                         .rename_axis('family').reset_index().assign(classifier=k))
        by_prompt.append(frame.groupby(['prompt_id','fold']).agg(n=('ok','size'),accuracy=('ok','mean'),
                        family_accuracy=('same','mean')).reset_index().assign(classifier=k))
        for field in ['word_count','tokens']:
            groups=pd.qcut(lens[field],4,labels=False)
            stats=frame.assign(size=lens[field]).groupby(groups).agg(n=('ok','size'),
                lo=('size','min'),hi=('size','max'),accuracy=('ok','mean')).rename_axis('quartile')
            lengths.append(stats.reset_index().assign(unit=field,classifier=k))
    write(pd.DataFrame(pairs).sort_values(['model','total'],ascending=[True,False]),PUB/'confused_pairs.csv')
    write(pd.concat(by_family),PUB/'family.csv')
    write(pd.DataFrame(summary),PUB/'error_summary.csv')
    write(pd.concat(lengths),PUB/'accuracy_length.csv')
    prompts=pd.concat(by_prompt)
    write(prompts,PRIV/'prompt_accuracy.csv')
    write(prompts.groupby('classifier').accuracy.describe(percentiles=[.1,.25,.5,.75,.9]),
          PUB/'accuracy_prompt_summary.csv',True)
    write(pd.concat(high),PRIV/'high_confidence_errors.csv')


if __name__=='__main__':
    ds=inputs()
    full=complete_curves()
    probs,pred=load_predictions(ds)
    write(pd.concat([ds.d[['id','prompt_id','fold','model']],pred],axis=1),PRIV/'predictions.csv')
    tables(ds,pred,full)
    diversity(ds,pred,probs)
    errors(ds,pred,probs)
