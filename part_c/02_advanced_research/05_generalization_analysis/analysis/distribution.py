"""Descriptive effects. No results of this script feed into model fitting."""
import re
import numpy as np
import pandas as pd
from tokenizers import Tokenizer
from inputs import LAB, ROOT, PRIV, PUB, SHARED, COLS, inputs, align, write, require, digest


def style_extra(text):
    sentences=[x.strip() for x in re.split(r'(?<=[!?.])\s+|\n+',text) if x.strip()]
    words=[re.findall(r"[a-z]+(?:'[a-z]+)?",s.lower()) for s in sentences]
    starts=[w[0] for w in words if w]
    ends=[w[-1] for w in words if w]
    sizes=np.array([len(w) for w in words],float)
    def ratio(a,b):
        return a/max(b,1)
    def repeat(x):
        return 1-ratio(len(set(x)),len(x)) if x else 0.
    return dict(start_repeat=repeat(starts),end_repeat=repeat(ends),
        step_words=ratio(np.abs(np.diff(sizes)).sum(),len(sizes)-1),
        start_len=ratio(sizes[0],sizes.mean()),end_len=ratio(sizes[-1],sizes.mean()),
        colon_open=float(':' in sentences[0]),ending_question=float(sentences[-1].endswith('?')),
        parens_sent=ratio(sum('(' in s and ')' in s for s in sentences),len(sentences)),
        double_space=100*ratio(len(re.findall(r' {2,}',text)),len(text)),
        comma_space=ratio(text.count(', '),text.count(',')),
        punct_cluster=100*ratio(len(re.findall(r'[!?.,;:]{2,}',text)),len(text)),
        upper_words=ratio(sum(w.isupper() and len(w)>1 for w in text.split()),len(text.split())))


def features(ds):
    def read(file):
        return align(pd.read_csv(PRIV/file,dtype={'id':str}),ds.d.id).reset_index(drop=True)
    new=read('new_tokens.csv')
    local=read('token_controls.csv')[COLS]
    require(new.shape==(2699,37) and list(local)==COLS,'unexpected token schema')
    extra=pd.DataFrame([style_extra(s) for s in ds.text])
    blocks={'new':new,'MPS':local,'style_extra':extra,
            'diff':pd.DataFrame(ds.blocks['q']-ds.blocks['Q'],columns=COLS)}
    for k,x in blocks.items():
        require(np.isfinite(x.values).all(),'invalid '+k)
        ds.blocks[k]=x.to_numpy()
    return pd.concat([ds.expanded.reset_index(drop=True),
        *[pd.DataFrame(ds.blocks[k],columns=COLS).add_prefix(pre+'_') for k,pre in [('q','q15'),('Q','q7')]],
        *[x.add_prefix(k+'_') for k,x in blocks.items() if k!='MPS']],axis=1)


def effects(a):
    """Balanced array [prompt, model, feature], population variances."""
    total=a.var((0,1))
    model=a.mean(0).var(0)
    prompt=a.mean(1).var(0)
    residual=(total-model-prompt).clip(0)
    norm=np.where(total>1e-16,total,np.nan)
    within=a.var(0).mean(0)
    np.testing.assert_allclose(within+model,total,rtol=1e-7,atol=1e-10)
    return dict(total=total,between_model=model,within_model=within,
                within_prompt=a.var(1).mean(0),between_prompt=prompt,
                eta_model=model/norm,eta_prompt=prompt/norm,eta_residual=residual/norm)


def check_parts(ds):
    a=ROOT/'part_a/checkpoint3/results/shared_prompt_folds.csv'
    b=ROOT/'part_b_eda/outputs/checkpoint2_length_features.csv'
    files=[a,b]
    def split(file):
        return pd.read_csv(file).set_index('prompt_id').fold.sort_index()
    require(split(a).equals(split(SHARED)),'A fold mismatch')
    lengths=align(pd.read_csv(b,dtype={'id':str}),ds.d.id).reset_index(drop=True)
    for col in ('model','prompt_id'):
        require(np.array_equal(lengths[col],ds.d[col]),'B mismatch '+col)
    require((ds.d.text.str.len()==lengths.char_count).all() and
            (ds.d.text.str.split().str.len()==lengths.word_count).all(),'B length mismatch')
    for kind in ('full_finetuning','lora_final'):
        for f,g in ds.d.groupby('fold'):
            file=ROOT/f'partD/outputs/phase3/{kind}/fold_{f+1}/validation_predictions.csv'
            v=align(pd.read_csv(file,dtype={'id':str}),g.id)
            require(np.array_equal(v.true_model,g.model) and np.array_equal(v.prompt_id,g.prompt_id),'D fold mismatch')
            files.append(file)
    write(pd.DataFrame([{'path':str(path.relative_to(ROOT)),'sha256':digest(path)}
        for path in ds.files+files]),PUB/'source_checksums.csv')
    tok=Tokenizer.from_file(str(LAB/'local/v5model/tokenizer.json'))
    tok.no_truncation()
    tok.no_padding()
    lengths['tokens']=[len(x.ids) for x in tok.encode_batch(list(ds.text),add_special_tokens=False)]
    lengths['over512']=(lengths.tokens>512).astype(int)
    lengths['fold']=ds.d.fold
    write(lengths.assign(id=ds.d.id),PRIV/'lengths.csv')
    return lengths


def summarize(ds,x):
    table=pd.crosstab(ds.groups,ds.d.model).reindex(columns=ds.labels)
    table.index.name='prompt_id'
    require(table.values.max()==1 and table.sum(axis=1).value_counts().to_dict()=={18:149,17:1},'cell check')
    write(table.assign(total=table.sum(axis=1)),PRIV/'completeness.csv',True)
    full=table.index[table.sum(axis=1)==18]
    ix=pd.MultiIndex.from_product([full,ds.labels])
    pos=pd.MultiIndex.from_frame(ds.d[['prompt_id','model']]).get_indexer(ix)
    require(pos.min()>=0,'unbalanced cells')
    data=x.to_numpy()[pos].reshape(len(full),18,-1)
    folds=ds.d.fold.to_numpy()[pos].reshape(len(full),18)[:,0]
    out=pd.DataFrame(effects(data),index=x.columns)
    per=[]
    for f in range(5):
        part=data[folds==f]
        sub=pd.DataFrame(effects(part),index=x.columns)
        per.append(sub.assign(fold=f,n_prompts=len(part)))
    byfold=pd.concat(per).rename_axis('feature').reset_index()
    write(byfold,PUB/'effect_by_fold.csv')
    out['eta_model_sd']=byfold.groupby('feature').eta_model.std()
    out['eta_model_min']=byfold.groupby('feature').eta_model.min()
    out['eta_model_max']=byfold.groupby('feature').eta_model.max()
    # Agreement between each fold's model means and the complementary means.
    comparisons=[]
    for f in range(5):
        u,v=data[folds==f].mean(0),data[folds!=f].mean(0)
        u,v=u-u.mean(0),v-v.mean(0)
        den=np.sqrt((u*u).sum(0)*(v*v).sum(0))
        comparisons.append(np.divide((u*v).sum(0),den,out=np.full(len(den),np.nan),where=den>1e-12))
    cc=pd.DataFrame(comparisons,columns=x.columns)
    out['model_profile_corr']=cc.mean()
    out['defined_folds']=cc.count()
    write(out.rename_axis('feature'),PUB/'effects.csv',True)
    print(out.sort_values('eta_model',ascending=False)[['eta_prompt','eta_model','model_profile_corr']].head(8))
    print(out.sort_values('eta_prompt',ascending=False)[['eta_prompt','eta_model']].head(8))
    corr=x.corr().to_numpy()
    i,j=np.where(np.triu(abs(corr)>=.95,1))
    write(pd.DataFrame({'a':x.columns[i],'b':x.columns[j],'r':corr[i,j]}),PUB/'correlated_features.csv')
    for name,by in [('model',ds.d.model),('fold',ds.d.fold)]:
        rows=[]
        for group,df in x.groupby(by):
            row=df.describe(percentiles=[.1,.25,.5,.75,.9]).T.rename_axis('feature').reset_index()
            rows.append(row.assign(**{name:group}))
        write(pd.concat(rows),PUB/f'features_by_{name}.csv')


if __name__=='__main__':
    ds=inputs()
    lengths=check_parts(ds)
    for name in ['model','fold']:
        stats=lengths.groupby(name).agg(n=('model','size'),prompts=('prompt_id','nunique'),
            words=('word_count','mean'),word_sd=('word_count','std'),chars=('char_count','mean'),
            tokens=('tokens','mean'),token_sd=('tokens','std'),token_median=('tokens','median'),
            token_p90=('tokens',lambda s:s.quantile(.9)),over512=('over512','sum'))
        write(stats,PUB/f'length_by_{name}.csv',True)
    summarize(ds,pd.concat([features(ds),lengths[['char_count','word_count','tokens','over512']]],axis=1))
