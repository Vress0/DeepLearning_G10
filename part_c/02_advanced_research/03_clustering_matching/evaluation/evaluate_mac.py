"""Compare CPU, MPS, optional 7B features and soft matching on identical prompt splits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from evaluate import ROOT, load_s3, paired
from evaluate_team import feature_sets, read_job
from joint import infer_groups, scale, votes
from mac_style import fit_cpu, score_cpu
from matching import group_logits, match_probabilities, match_scores
from relative_style import content_vectors, fit_style, reliable_groups, soft_capacity
from run_round import batches, summarize
from simulate_submission import POOL, cached_scores
from v7 import cluster_v7, scores_v7

RESULTS = ROOT/'local/mac_results'


def load_gpu(data,labels,folds):
    from mac_roberta import signature, OUT, check_oof
    key = signature(data,labels)
    scores = np.full((len(data),len(labels)),np.nan)
    for fold in folds:
        with np.load(OUT/f'fold{fold}.npz',allow_pickle=False) as record:
            check_oof(record,fold,data,labels,key)
            scores[data.fold==fold] = record['logits']
    return scores


def extra_inputs(data,labels,x,csv,words):
    extra = {}
    if csv:
        name,large = read_job(csv,data.id)
        if name!='Qwen7B':
            raise ValueError('Expected g10_Qwen7B.csv')
        extra = feature_sets(x,{name:large})
        del extra['V5']
        extra['contrast'] = np.column_stack((x,large-x[:,-large.shape[1]:]))
    if words:
        from paired_words import paired_evidence, pool_rows
        from typography import typography
        pool = pool_rows(POOL,data.text)
        print('External rows',len(pool),flush=True)
        extra['typography'] = np.column_stack((x,typography(data.text)))
        blocks = []
        for view in ('words','phrases','syntax'):
            stats = paired_evidence(pool,data.text,labels,view)
            extra[view] = np.column_stack((x,stats))
            blocks.append(stats)
        extra['combined'] = np.column_stack([x]+blocks)
    return extra


def compare_batch(models,x,base,texts,cpu=None,gpu=None,other=None):
    groups = reliable_groups(content_vectors(texts),infer_groups(texts),base.shape[1])
    new = cluster_v7(texts)
    raw = group_logits(models,x,groups)
    before = (raw+base)*.5
    second = (group_logits(models,x,new)+base)*.5
    a = soft_capacity(before,groups)
    b = soft_capacity(second,new)
    c = match_probabilities(before,groups)
    d = match_probabilities(second,new)
    candidates = dict(V5=a,V7=(a+b)/2,match=c,V8=(c+d)/2)
    for name,(fit,features) in (other or {}).items():
        candidates[name] = scores_v7(fit,None,features,base,groups)
        variant = {'V5_Qwen7B':'V8_both_sizes','V4_Qwen7B':'V8_7B_only',
                   'contrast':'V8_contrast'}.get(name)
        if variant:
            candidates[variant] = (match_scores(fit,features,base,groups)
                                   +match_scores(fit,features,base,new))/2
    if cpu is not None:
        rank,trees = score_cpu(cpu,x,groups,raw)
        candidates['V5_rank'] = soft_capacity(before+.25*(rank-raw),groups)
        candidates['V5_trees'] = soft_capacity(before+.20*(trees-raw),groups)
    if gpu is not None:
        if gpu.shape != base.shape or not np.isfinite(gpu).all():
            raise ValueError('Incomplete GPU scores')
        candidates['RoBERTa'] = gpu
        fused = .85*before+.15*scale(gpu)
        other_fused = .85*second+.15*scale(gpu)
        candidates['V5_RoBERTa'] = soft_capacity(fused,groups)
        candidates['V8_RoBERTa'] = (match_probabilities(fused,groups)
                                    + match_probabilities(other_fused,new))/2
    return candidates


def save_results(data,table,pred,folds,path):
    previous = pd.read_csv(ROOT/'03_clustering_matching/results/v7_folds.csv')
    merged = table.merge(previous[['fold','case','seed','V5','consensus']],on=['fold','case','seed'],
                         validate='1:1',suffixes=('','_old'))
    assert len(merged)==11*len(folds) and len(table)==16*len(folds)
    np.testing.assert_allclose(merged.V5,merged.V5_old,atol=1e-7)
    np.testing.assert_allclose(merged.V7,merged.consensus,atol=1e-7)
    summary = summarize(table)
    if len(folds)!=5:
        summary['review'] = False
    held = data.loc[pred.index]
    hits = pred.eq(held.model,axis=0)
    pairs = [('V5',k) for k in pred if k!='V5'] + [('V7','V8')]
    pairs.extend(('V8',name) for name in pred if name.startswith('V8_'))
    report = paired(held,pred,pairs)
    report['rescued'] = [int((~hits[a]&hits[b]).sum()) for a,b in pairs]
    report['lost'] = [int((hits[a]&~hits[b]).sum()) for a,b in pairs]
    path.mkdir(parents=True,exist_ok=True)
    table.to_csv(path/'folds.csv',index=False)
    summary.to_csv(path/'summary.csv',index_label='candidate')
    report.to_csv(path/'paired.csv',index=False)
    hits.groupby(held.model).mean().to_csv(path/'recall.csv')
    held[['id','fold','model']].join(pred).to_csv(path/'predictions.csv',index=False)
    print(summary.round(5).to_string(),report.round(5).to_string(index=False),path,sep='\n')
    return summary


def evaluate(mode,folds,csv=None,words=False):
    data,labels,_ = load_s3()
    gpu = load_gpu(data,labels,folds) if mode!='cpu' else None
    ids,order,p3,margins,x = cached_scores('v5')
    if not ids.equals(pd.Index(data.id)) or not np.array_equal(labels,order):
        raise ValueError('Cached ID or label order mismatch')
    base = votes(p3,margins)['blend']
    extra = extra_inputs(data,labels,x,csv,words)
    results,full = [],[]
    for fold in folds:
        train,valid = data[data.fold!=fold], data[data.fold==fold]
        assert set(train.prompt_id).isdisjoint(valid.prompt_id)
        args = train.model.to_numpy(),train.prompt_id.to_numpy(),labels
        models = fit_style(x[train.index],*args)
        cpu = fit_cpu(x[train.index],*args) if mode!='gpu' else None
        fits = {name:fit_style(inputs[train.index],*args) for name,inputs in extra.items()}
        for case,seed,batch in batches(valid,labels):
            idx = batch.index
            assert set(batch.model)==set(labels)
            other = {name:(fits[name],inputs[idx]) for name,inputs in extra.items()}
            scores = compare_batch(models,x[idx],base[idx],batch.text.tolist(),cpu,
                                   gpu[idx] if gpu is not None else None,other)
            pred = pd.DataFrame({k:labels[p.argmax(1)] for k,p in scores.items()},index=idx)
            row = dict(case=case,seed=seed,fold=fold,rows=len(batch))
            row.update({k:balanced_accuracy_score(batch.model,pred[k]) for k in pred})
            if case=='full':
                full.append(pred)
                print('Finished',fold,row,flush=True)
            results.append(row)
    tag = mode+('_7b' if csv else '')+('_words' if words else '')
    path = RESULTS/(tag if len(folds)==5 else f'{tag}_fold{folds[0]}')
    return save_results(data,pd.DataFrame(results),pd.concat(full).sort_index(),folds,path)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['gpu','cpu','both'],default='both')
    parser.add_argument('--fold',type=int,choices=range(5))
    parser.add_argument('--qwen7b',type=Path)
    parser.add_argument('--words',action='store_true',help='Include the additional external-pool profiles')
    args=parser.parse_args()
    evaluate(args.mode,range(5) if args.fold is None else [args.fold],args.qwen7b,args.words)
