"""核對 A/C/D 共用外層 fold；只讀既有成果，不重新訓練。Python 3.10+。"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

A = Path('part_a/checkpoint3/results')
C = Path('part_c/01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds')
D = Path('partD/outputs/phase3')
CP2 = Path('part_a/checkpoint2/results/fold_assignments.csv')
FOLDS = set(range(5))


def require(condition, message):
    # 不用 assert，避免 python -O 關閉檢查。
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_table(path):
    rows = read_csv(path)
    mapping = {r['prompt_id']: int(r['fold']) for r in rows}
    require(len(rows) == len(mapping) == 150, f'{path}: prompt 缺漏或重複')
    require(all(mapping) and set(mapping.values()) == FOLDS, f'{path}: prompt/fold 不合法')
    require(Counter(mapping.values()) == {k: 30 for k in FOLDS}, f'{path}: 每折應有 30 個 prompt')
    return mapping


def load_d(repo, method, mapping):
    # 真實 fold 以 validation_predictions.csv 所在目錄為準，fold_1 對應 0。
    rows = {}
    for k in range(5):
        path = repo / D / method / f'fold_{k+1}' / 'validation_predictions.csv'
        for r in read_csv(path):
            ident, prompt, label = r['id'], r['prompt_id'], r['true_model']
            require(ident and prompt and label, f'{path}: 空 ID/prompt/model')
            require(ident not in rows, f'{method}: 重複文章 ID {ident}')
            require(mapping.get(prompt) == k, f'{method}: 文章 {ident} fold 不一致')
            if r.get('fold') not in (None, ''):
                require(int(r['fold']) == k, f'{method}: CSV fold 與目錄不同')
            rows[ident] = (prompt, label, k)
    require(len(rows) == 2699, f'{method}: 非 2699 篇')
    require({v[0] for v in rows.values()} == set(mapping), f'{method}: prompt 不完整')
    require(len({v[1] for v in rows.values()}) == 18, f'{method}: 非 18 類')
    return rows


def distribution(rows):
    result = []
    for k in range(5):
        tr = [v for v in rows.values() if v[2] != k]
        va = [v for v in rows.values() if v[2] == k]
        tp, vp = {v[0] for v in tr}, {v[0] for v in va}
        tc, vc = {v[1] for v in tr}, {v[1] for v in va}
        require(not tp & vp and len(tp) == 120 and len(vp) == 30,
                f'fold {k}: prompt 隔離失敗')
        require(len(tc) == len(vc) == 18, f'fold {k}: 類別不完整')
        result.append(dict(fold=k, train_rows=len(tr), val_rows=len(va),
                           train_prompts=len(tp), val_prompts=len(vp),
                           prompt_overlap=len(tp & vp), train_classes=len(tc), val_classes=len(vc)))
    return result


def check_split(path, expected, c_style=False):
    rows = read_csv(path)
    by_fold = {int(r['fold']): r for r in rows}
    require(len(rows) == 5 and set(by_fold) == FOLDS, f'{path}: fold 不完整')
    for want in expected:
        k = want['fold']
        for field, value in want.items():
            # C 的 CSV 無 train_classes 欄位；由 D 直接計算及 C 執行檢查補足。
            if c_style and field == 'train_classes':
                continue
            column = {'train_rows': 'n_train', 'val_rows': 'n_val'}.get(field, field) if c_style else field
            require(int(by_fold[k][column]) == value, f'{path}: fold {k} {field} 不一致')


def verify(repo):
    ap, cp = repo / A / 'shared_prompt_folds.csv', repo / C / 'fold_source/shared_prompt_folds.csv'
    mapping = load_table(ap)
    # Windows Git 可能將 LF 轉成 CRLF；還原行尾後再比對來源 blob 的內容。
    a_bytes = ap.read_bytes().replace(b'\r\n', b'\n')
    c_bytes = cp.read_bytes().replace(b'\r\n', b'\n')
    require(load_table(cp) == mapping and a_bytes == c_bytes, 'A/C 共用表不一致')
    digest = hashlib.sha256(a_bytes).hexdigest()
    full = load_d(repo, 'full_finetuning', mapping)
    lora = load_d(repo, 'lora_final', mapping)
    require(full == lora, 'D Full Fine-tuning 與 LoRA final 的 ID/prompt/label/fold 不一致')

    # CP2 舊 fold 不必與 CP3 相同；僅比較資料身分與真實標籤。
    old_rows = read_csv(repo / CP2)
    old = {r['id']: (r['prompt_id'], r['model']) for r in old_rows}
    require(len(old_rows) == len(old) == 2699, 'A CP2 ID 缺漏或重複')
    require(old == {i: v[:2] for i, v in full.items()}, 'A CP2 與 D 資料身分不一致')
    dist = distribution(full)
    check_split(repo / A / 'split_checks.csv', dist)
    check_split(repo / C / 'results/cp2/split_checks.csv', dist, True)
    audit = read_json(repo / A / 'audit.json')
    for key, expected in dict(samples=2699, prompts=150, classes=18, matched_ids=2699,
                              matched_d_fold_ids=2699, prompt_overlap_per_fold=[0]*5).items():
        require(audit.get(key) == expected, f'A audit.json: {key} 不一致')

    for stage in ('cp2', 'fusion', 'stacking'):
        config = read_json(repo / C / 'results' / stage / 'run_config.json')
        f = config['folds']
        require(f.get('fold_file_sha256') == digest and f.get('identical_to_git_source') is True
                and f.get('matches_partD_validation_predictions') is True
                and f.get('n_docs') == 2699 and config.get('smoke') is False,
                f'C {stage}: 執行紀錄未通過 fold 核對')

    # 證據層級分開記錄：執行紀錄不是直接逐篇核對。
    out = []
    def add(check, evidence_type, scope, result, status, evidence):
        out.append(dict(check=check, evidence_type=evidence_type, scope=scope,
                        result=result, status=status, evidence=evidence))
    add('A 與 C 共用表', '直接比對檔案內容（LF 正規化）', '150 個 prompt', '150/150', '通過', f'SHA-256 {digest}')
    for method, title in [('full_finetuning','Full Fine-tuning'), ('lora_final','LoRA final')]:
        add(f'共同表與 D {title}', '直接逐篇比對', '2699 篇', '2699/2699', '通過', f'D {method}/fold_1–5/validation_predictions.csv')
    add('D Full Fine-tuning 與 LoRA final', '直接逐篇比對', '2699 個文章 ID', '2699/2699', '通過', 'ID、prompt、真實標籤、fold')
    add('A CP2 與 D 資料身分', '直接逐篇比對', '2699 篇', '2699/2699', '通過', 'ID、prompt、真實標籤；不要求 CP2 舊 fold 相同')
    add('A CP3 實際使用折次', '原始執行紀錄', '2699 篇', '2699/2699（紀錄）', '通過（依紀錄）', 'A audit.json；未獨立重跑訓練')
    for stage, title in [('cp2','CP2 特徵工程'),('fusion','Fusion'),('stacking','Stacking')]:
        add(f'C {title}', '執行紀錄、共同表', '2699 篇', '2699/2699（紀錄）', '通過（依紀錄）', f'C results/{stage}/run_config.json；逐篇 cache 未上傳')
    add('D Baseline / Frozen / Ensemble', '原研究報告及分析流程', '2699 篇', '未獨立逐篇核對', '依報告採用相同折次', 'PHASE3_REPORT.md；baseline fold_assignments.csv 未在來源快照追蹤')
    add('A/C 每折資料分布', '直接核對 split_checks.csv 與 D 計算值', '5 折', '5/5', '通過', '每折 30 個驗證 prompt、120 個訓練 prompt，重疊 0')
    return out, dist


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    # 全部核對通過才寫入；失敗時舊輸出不代表本次成功。
    audit, dist = verify(args.repo)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'fold_audit.csv', audit)
    write_csv(args.out / 'fold_distribution.csv', dist)
    print('PASS: A/C table 150/150; D Full/LoRA 2699/2699; A CP2 IDs 2699/2699; 5 folds, no prompt overlap.')
    print('C execution: verified via logs; D other methods: report-level evidence only.')
    print(f'Output: {args.out.resolve()}')


if __name__ == '__main__':
    main()
