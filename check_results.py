"""Check aggregate metrics offline, with optional row-level checks for authorized local OOF files."""
from pathlib import Path
import csv, statistics as stats, math
from collections import Counter
ROOT = Path(__file__).resolve().parent
def rows(name):
    with (ROOT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(ok, msg):
    if not ok:raise ValueError(msg)
def close(a,b,tag=''):
    check(math.isclose(float(a),float(b),abs_tol=1e-8),f'{tag}: {a} vs {b}')
def run():
    results = 'checkpoint4/results/'
    A='part_a/checkpoint3/';C='part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/'
    V='part_c/02_advanced_research/';E=V+'05_generalization_analysis/results/'
    data=rows('part_b_eda/outputs/checkpoint2_length_features.csv')
    check(len(data)==len(set(r['id'] for r in data))==2699,'ID')
    fold={r['prompt_id']:int(r['fold']) for r in rows(A+'results/shared_prompt_folds.csv')}
    check(Counter(fold.values())=={j:30 for j in range(5)},'groups')
    check(rows(A+'results/shared_prompt_folds.csv')==rows(C+'fold_source/shared_prompt_folds.csv'),'split')
    support=Counter(r['model'] for r in data)
    check(len(support)==18 and support['claude-fable-5']==149 and max(support.values())==150,'classes')
    check(Counter(fold[r['prompt_id']] for r in data)=={0:539,1:540,2:540,3:540,4:540},'fold sizes')
    short=[r for r in data if r['word_count']=='59']
    check(len(short)==22 and len({r['model'] for r in short})==18,'59 words')
    words=[int(r['word_count']) for r in data]
    print('n =',len(data),'prompts =',len(fold),'classes =',len(support),'words mean / median =',round(stats.mean(words),2), stats.median(words))
    by_id={r['id']:(r['prompt_id'],r['model']) for r in data}
    for mode in ['full_finetuning','lora_final']:
        seen=set()
        for j in range(5):
            for r in rows('partD/outputs/phase3/'+mode+f'/fold_{j+1}/validation_predictions.csv'):
                key=r['id']
                check(key not in seen and fold[r['prompt_id']]==j and by_id[key]==(r['prompt_id'],r['true_model']),mode)
                seen.add(key)
        check(seen==set(by_id),mode)
    print('A/B/C/D identity and prompt split audit OK')
    perf=rows(A+'final_summary/model_fold_scores.csv')
    summary=rows(A+'final_summary/model_summary.csv')
    for r in summary:
        code=r['experiment'];sub=[d for d in perf if d['experiment']==code]
        check(len(sub)==5,code)
        acc=[float(d['balanced_accuracy']) for d in sub]
        close(stats.mean(acc),r['mean_ba'],code)
        close(stats.stdev(acc),r['sd_ba_sample'],code)
        close(stats.mean(float(d['macro_f1']) for d in sub),r['mean_macro_f1'],code)
        print(f"{code:7} BA {stats.mean(acc):.4%}, SD {stats.stdev(acc)*100:.3f} pp")
    m=rows(C+'results/stacking/confusion_matrix_S3_soft_vote.csv')
    check(len(m)==18,'S3 labels')
    for r in m:check(sum(int(r[z]) for z in support)==support[r['']],'row count')
    ba=stats.mean(int(r[r['']])/support[r['']] for r in m)
    close(ba,.3852398707432265,'S3')
    print('S3 pooled BA',f'{ba:.4%}')
    r=next(r for r in rows(E+'lora_v9_01234_paired.csv') if r['scope']=='pooled')
    close(100*(float(r['blend_ba'])-float(r['word_ba'])),r['delta_pp'],'V9')
    ctrl=rows('checkpoint4/results/cd_frozen.csv')
    close(ctrl[0]['pooled_ba_pct'],100*float(r['blend_ba']),'C + D')
    print('V9 Word with LoRA',r['blend_ba'],'net corrections',int(r['rescued'])-int(r['lost']))
    for r in ctrl:close(float(r['pooled_ba_pct'])-float(ctrl[0]['pooled_ba_pct']),r['delta_pp'],'D mixture')
    for entry in rows(results+'cd_rebuilt.csv'):
        close(float(entry['pooled_ba_pct'])-float(ctrl[0]['pooled_ba_pct']),entry['delta_pp'],'D rebuilt')
    if (ROOT/'evidence/ensemble_probabilities.csv').is_file():
        # Re-score each mixture using archived out-of-fold probabilities and no ML libraries.
        matrices=rows('evidence/ensemble_probabilities.csv')
        check(len(matrices)==len(data) and {r['id'] for r in matrices}==set(by_id),'probability IDs')
        labels=[k[2:] for k in matrices[0] if k.startswith('C_')]
        check(set(labels)==set(support),'class order')
        pr={}
        for r in matrices:
            check((r['prompt_id'],r['model'])==by_id[r['id']] and int(r['fold'])==fold[r['prompt_id']],'provenance')
        for name in ['C','D2','D54']:
            pr[name]=[[float(r[name+'_'+k]) for k in labels] for r in matrices]
            check(all(min(a)>=0 and max(a)<=1 and abs(sum(a)-1)<1e-5 for a in pr[name]),'probability range')
        for branch,table in [('D2',ctrl),('D54',rows('checkpoint4/results/cd_rebuilt.csv'))]:
            for r in table:
                w=int(r['d_pct'])/100
                predictions=[]
                for a,b in zip(pr['C'],pr[branch]):
                    scores=[(1-w)*u+w*v for u,v in zip(a,b)]
                    predictions.append(labels[scores.index(max(scores))])
                hits=[pred==d['model'] for pred,d in zip(predictions,matrices)]
                if w==0:reference=hits
                accurate=Counter(pred for pred,ok in zip(predictions,hits) if ok)
                predicted=Counter(predictions)
                ba=stats.mean(accurate[k]/support[k] for k in labels)
                macro=stats.mean(2*accurate[k]/(support[k]+predicted[k]) for k in labels)
                close(100*ba,r['pooled_ba_pct'],'BA')
                close(100*macro,r['macro_f1_pct'],'F1')
                check(sum(ok and not old for ok,old in zip(hits,reference))==int(r['rescued']),'fixed')
                check(sum(old and not ok for ok,old in zip(hits,reference))==int(r['lost']),'hurt')
            print(branch,'all six mixtures re-scored from 2699 x 18 probabilities')
        import runpy
        runpy.run_path(str(ROOT/'team_analysis.py'))['verify']()
    else:
        print('Aggregate checks only. Private probability matrix not supplied.')
    groups = rows(results+'length_comparison.csv')
    check(sum(int(r['n']) for r in groups)==2699 and len(groups)==4,'strata')
    for r in groups:
        check(int(r['combined'])-int(r['c'])==int(r['rescued'])-int(r['lost']),'length delta')
        check(sum(int(r[k]) for k in ('both','only_c','only_d','neither'))==int(r['n']),'both')
    check([sum(int(r[k]) for r in groups) for k in ('rescued','lost','changed_both_wrong')]==[46,43,38],'changed predictions')
    scores=rows(results+'v12_paired.csv')
    ledger=rows(results+'v12_class_impact.csv')
    for r in scores:
        group=[a for a in ledger if a['method']==r['method']]
        check(len(group)==18 and sum(int(a['n']) for a in group)==4000,'18 classes')
        for key in ('fixed','hurt'):
            check(sum(int(a[key]) for a in group)==int(r[key]),key)
        for a in group:
            close(100*(int(a['fixed'])-int(a['hurt']))/(18*int(a['n'])),a['contribution_pp'],a['label'])
        close(sum(float(a['contribution_pp']) for a in group),r['delta_pp'],r['method'])
        close((float(r['ba'])-float(r['base']))*100,r['delta_pp'])
        print(r['method'],'class contributions verified',round(float(r['delta_pp']),4),'pp')
    km=next(a for a in ledger if a['method']=='PB115-K' and a['label']=='kimi-k3')
    close(float(km['recall_before'])*int(km['n']),17)
    close(float(km['recall_after'])*int(km['n']),28)
    selected=[float(r['deberta_weight']) for r in rows(results+'d_weights.csv') if r['selected']=='True']
    check(selected==[.2,.2,.2,.3,.2],'nested fold weights')
    validation = rows(results+'v13_validation.csv')
    check({r['experiment'] for r in validation}=={'scale','confirm','guard-confirm'},'validation settings')
    for r in validation:
        close((float(r['ba'])-float(r['base']))*100,r['delta_pp'],r['experiment'])
    for pair in rows(results+'d_ablation.csv'):
        d = float(pair['ba_after'])-float(pair['ba_before'])
        check(abs(d*100-float(pair['delta_pp'])) < .000001,pair['new'])
    s=rows(results+'public_scores.csv')
    complete=[r for r in s if r['status']=='COMPLETE']
    check(len(s)==13 and len(complete)==12,'13 entries including one rerun failure')
    best=max(float(r['public_score']) for r in complete)
    check(best==.716 and {r['version'] for r in complete if float(r['public_score'])==best}=={'V12 K Contrast','V13 Flash Syntax'},'public score')
    print('All checks passed. Archived public score:',best)

if __name__=='__main__':
    run()
