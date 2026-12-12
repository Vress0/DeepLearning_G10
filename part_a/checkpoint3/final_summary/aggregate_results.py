"""從 A/C/D 各折分數重算平均 BA、樣本 SD、平均 Macro-F1，不重新訓練。"""
import argparse
import math
import statistics
from pathlib import Path
from verify_folds import A, C, D, FOLDS, read_csv, read_json, require, write_csv

# 每個模型的顯示名稱、來源 row key、研究用途；分數不硬編碼。
# S1=E4、S2=T1，先核對逐折分數再去除重複列。
E = [('E1','Word TF-IDF','E1','正式交叉驗證',''),
     ('E2','Word + Char TF-IDF','E2','正式交叉驗證',''),
     ('E3','僅文體特徵','E3','正式交叉驗證',''),
     ('E4','Word + Char TF-IDF + 文體','E4','正式交叉驗證','與 S1 同一結果'),
     ('E5a','Word + Char + 文體（MI 篩選）','E5a','正式交叉驗證',''),
     ('E5b','Word + Char + 文體（η² 篩選）','E5b','正式交叉驗證','')]
T = [('T0','Frozen RoBERTa','T0_transformer','正式交叉驗證',''),
     ('T1','RoBERTa + 122 項文體特徵','T1_transformer_stylo122','正式交叉驗證','與 S2 同一結果'),
     ('T2','RoBERTa + 94 項文體特徵','T2_transformer_stylo94','正式交叉驗證','')]
S = [('S3','等權重 Soft Voting','S3_soft_vote','C 選定提交','依事前規則選定；與 S1 的改善無法判定'),
     ('S4','加權 Soft Voting','S4_weighted_vote','正式交叉驗證','最高觀察 BA；未依提交規則選定'),
     ('S5','Stacking（LR）','S5_stacking_lr','正式交叉驗證','')]
DM = [('D1','TF-IDF + Logistic Regression','TF-IDF + Logistic Regression','基準模型','與 A/C 的特徵設定不同'),
      ('D2','Frozen DeBERTa + Logistic Regression','Frozen DeBERTa + Logistic Regression','D 選定最終模型','Phase 4 全資料 fit 不另有獨立驗證分數'),
      ('D3','DeBERTa Full Fine-tuning','DeBERTa Full Fine-tuning','正式交叉驗證',''),
      ('D4','DeBERTa LoRA（Final）','DeBERTa LoRA (final)','正式交叉驗證',''),
      ('D5','LoRA 初始診斷','LoRA initial LR diagnostic','診斷用途','非主要候選模型'),
      ('D6','等權重 Soft Voting','soft_vote_equal','正式交叉驗證',''),
      ('D7','Weighted Voting','weighted_vote_group_cv','探索性','未使用完整 nested cross-fitting'),
      ('D8','Stacking','stacking_group_oof','探索性','未使用完整 nested cross-fitting')]


def group_folds(repo, path, key=None, f1_column='macro_f1'):
    groups = {}
    for row in read_csv(repo / path):
        model = row[key] if key else 'A-CP3'
        k = int(row['fold'])
        ba, f1 = float(row['balanced_accuracy']), float(row[f1_column])
        require(k in FOLDS and 0 <= ba <= 1 and 0 <= f1 <= 1, f'{path}: 指標或 fold 不合法')
        folds = groups.setdefault(model, {})
        require(k not in folds, f'{path}: {model} fold {k} 重複')
        folds[k] = (ba, f1)
    for model, folds in groups.items():
        require(set(folds) == FOLDS, f'{path}: {model} 未完整涵蓋五折')
    return groups


def stats(folds):
    ba = [folds[k][0] for k in range(5)]
    f1 = [folds[k][1] for k in range(5)]
    # statistics.stdev 使用 n-1 分母，即 ddof=1。
    return statistics.mean(ba), statistics.stdev(ba), statistics.mean(f1)


def same(a, b):
    return all(math.isclose(x, y, rel_tol=0, abs_tol=1e-9) for x, y in zip(a, b))


def aggregate(repo):
    results, detail = [], []
    a_fold, a_ref = A/'fold_scores.csv', A/'summary.csv'
    a = group_folds(repo, a_fold)
    e_fold, e_ref = C/'results/cp2/fold_metrics.csv', C/'results/cp2/experiment_summary.csv'
    t_fold, t_ref = C/'results/fusion/fold_metrics_ensemble.csv', C/'results/fusion/performance_summary.csv'
    s_fold, s_ref = C/'results/stacking/fold_metrics.csv', C/'results/stacking/performance_summary.csv'
    d_fold, d_ref = D/'comparison/final/fold_comparison_all.csv', D/'comparison/final/fold_metric_mean_std.csv'
    e, t, s, d = (group_folds(repo,e_fold,'experiment'), group_folds(repo,t_fold,'condition'),
                  group_folds(repo,s_fold,'condition'), group_folds(repo,d_fold,'model','f1_macro'))
    for first, second in [(e['E4'], s['S1_tfidf_stylo']), (t['T1_transformer_stylo122'], s['S2_roberta_stylo'])]:
        require(all(same(first[k], second[k]) for k in FOLDS), 'C S1/E4 或 S2/T1 的逐折分數不同，不可去重')
    decision = read_json(repo / C / 'results/submission_decision.json')
    require(decision.get('submit') == 'S3_soft_vote' and decision['S1_to_S3_wording']['verdict'] == '無法判定',
            'C 提交決策改變，請先更新報告的模型狀態與結論')

    def add_group(part, specs, groups, fold_path, ref_path, ref_key, columns):
        refs = read_csv(repo / ref_path)
        by_key = {r[ref_key] if ref_key else 'A-CP3': r for r in refs}
        require(len(by_key) == len(refs), f'{ref_path}: summary key 重複')
        for exp, name, key, status, note in specs:
            folds = groups[key]
            values = stats(folds)
            recorded = tuple(float(by_key[key][col]) for col in columns)
            require(same(values, recorded), f'{part}/{exp}: 重算分數與既有 summary 不一致：{values} vs {recorded}')
            results.append(dict(part=part, experiment=exp, model=name, mean_ba=f'{values[0]:.12f}',
                sd_ba_sample=f'{values[1]:.12f}', mean_macro_f1=f'{values[2]:.12f}', status=status,
                source_file=fold_path.as_posix(), source_row=key, reference_summary=ref_path.as_posix(), note=note))
            for k in range(5):
                detail.append(dict(part=part, experiment=exp, fold=k, balanced_accuracy=f'{folds[k][0]:.15g}',
                                   macro_f1=f'{folds[k][1]:.15g}', source_file=fold_path.as_posix(), source_row=key))
    add_group('A',[('A-CP3','TF-IDF + Logistic Regression','A-CP3','基準模型','Word/Char TF-IDF；固定 C=1')],a,a_fold,a_ref,None,('mean_BA','std_BA_sample','mean_macro_F1'))
    add_group('C',E,e,e_fold,e_ref,'experiment',('balanced_accuracy_mean','balanced_accuracy_std','macro_f1_mean'))
    add_group('C',T,t,t_fold,t_ref,'key',('ba_mean','ba_std','f1_mean'))
    add_group('C',S,s,s_fold,s_ref,'key',('ba_mean','ba_std','f1_mean'))
    add_group('D',DM,d,d_fold,d_ref,'model',('balanced_accuracy_mean','balanced_accuracy_std','f1_macro_mean'))
    require(len(results) == 21 and len(detail) == 105, '實驗數量不符（預期 21 × 5）')
    return results, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    summary, detail = aggregate(args.repo)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'model_summary.csv', summary)
    write_csv(args.out / 'model_fold_scores.csv', detail)
    print('PASS: 21 experiments x 5 folds; all metrics match source summaries; sample SD (ddof=1).')
    top = max(summary, key=lambda r: float(r['mean_ba']))
    print(f'Highest observed mean BA: {top["part"]}/{top["experiment"]} = {float(top["mean_ba"]):.2%}; not a significance test.')
    print(f'Output: {args.out.resolve()}')


if __name__ == '__main__':
    main()
