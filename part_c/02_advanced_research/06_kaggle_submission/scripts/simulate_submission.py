"""Offline Name That LLM submission rehearsal for the trusted G10 notebooks."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
CP3 = ROOT.parent / '01_stylometry_and_fusion/CP3/C_kaggle_submission'
DATA = ROOT.parent / 'name-that-llm'
FOLDS = ROOT.parent / '01_stylometry_and_fusion/CP3/C_checkpoint3_unified_folds/fold_source/shared_prompt_folds.csv'
ASSETS = CP3 / 'kaggle_dataset/c-s3-assets'
POOL = ROOT / 'local/pool_v1.parquet'
BOOKS = {'s3': CP3 / 'submission_s3_soft_voting.ipynb',
         'v2': ROOT / '06_kaggle_submission/notebooks/g10_external_soft.ipynb', 'v3': ROOT / '06_kaggle_submission/notebooks/g10_v3_calibrated.ipynb',
         'v4': ROOT / '06_kaggle_submission/notebooks/g10_v4_relative.ipynb', 'v5': ROOT / '06_kaggle_submission/notebooks/g10_v5_qwen.ipynb',
         'v7': ROOT / '06_kaggle_submission/notebooks/g10_v7_consensus.ipynb', 'v8': ROOT / '06_kaggle_submission/notebooks/g10_v8_matching.ipynb',
         'v9': ROOT / '06_kaggle_submission/notebooks/g10_v9_agreement.ipynb','v9word': ROOT / '06_kaggle_submission/notebooks/g10_v9_word.ipynb'}
QWEN_VERSIONS = ('v5','v7','v8','v9','v9word')
STYLE_VERSIONS = ('v4', *QWEN_VERSIONS)


def holdout(data, folds, fold, cap, seed):
    assignment = data.prompt_id.map(folds)
    if assignment.isna().any() or not data.id.is_unique or data.isna().any().any():
        raise ValueError('訓練資料有缺值、重複 ID 或未對應的題目')
    train = data.loc[assignment != fold].copy()
    hidden = data.loc[assignment == fold].copy()
    if hidden.empty or set(train.model) != set(hidden.model):
        raise ValueError('訓練與留出折需要包含相同的所有模型')
    if cap:
        hidden = hidden.sample(frac=1, random_state=seed).groupby('prompt_id').head(cap)
    hidden = hidden.sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    return train, hidden


def write_inputs(directory, train, hidden):
    directory.mkdir()
    train.to_csv(directory / 'train.csv', index=False)
    hidden[['id', 'text']].to_csv(directory / 'test.csv', index=False)
    hidden[['id']].assign(model=train.model.iloc[0]).to_parquet(
        directory / 'sample_submission.parquet', index=False)


# Plain Python code cells run in one clean interpreter, separate from the grader.
RUNNER = """
import nbformat, sys
book = nbformat.read(sys.argv[1], as_version=4)
nbformat.validate(book)
scope = {'__name__': '__main__'}
for number, cell in enumerate(book.cells, 1):
    if cell.cell_type == 'markdown' and cell.source.startswith('## '):
        print(cell.source.splitlines()[0], flush=True)
    if cell.cell_type == 'code':
        print(f'Cell {number}/{len(book.cells)}', flush=True)
        exec(compile(cell.source, f'{sys.argv[1]} cell {number}', 'exec'), scope)
"""


def simulation_assets(source, destination):
    """Isolate the local NLTK download without changing the original CP3 dataset."""
    manifest = source / 'MANIFEST.sha256'
    cache = source / 'code' / 'nltk_data'
    if not cache.is_dir() or not manifest.is_file():
        return source
    if any(line.split(maxsplit=1)[1].startswith('code/nltk_data/')
           for line in manifest.read_text().splitlines() if line.strip()):
        return source
    # Keep the bundled code/stylo_kit/nltk_data and any other extra files.
    # The unmodified notebook still checks every hash and rejects unlisted files.
    print('本機暫存副本略過未列入清單的 code/nltk_data，保留原始檔案和完整性檢查。')
    return shutil.copytree(source, destination, symlinks=True,
                           ignore=lambda path, names: ['nltk_data'] if Path(path) == cache.parent else [])


def rerun(book, inputs, output, assets=ASSETS):
    env = dict(os.environ, NTL_COMP_DIR=str(inputs), NTL_TEST_CSV=str(inputs / 'test.csv'),
               NTL_ASSET_DIR=str(assets), NTL_OUT_DIR=str(output), G10_POOL=str(POOL),
               G10_QWEN=os.environ.get('G10_QWEN', str(ROOT/'local/v5model')),
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               OMP_NUM_THREADS='4')
    env.pop('PYTHONOPTIMIZE', None)
    log = output / 'notebook.log'
    with log.open('w', buffering=1) as f, subprocess.Popen(
        [sys.executable, '-u', '-c', RUNNER, str(book)], cwd=output, env=env,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as proc:
        for line in proc.stdout:
            f.write(line)
            if line.startswith('## '):
                print('  ' + line[3:].strip(), flush=True)
            elif line.startswith('Qwen ') and '/' in line and line.split()[1].isdigit():
                print('  ' + line.strip(), flush=True)
    if proc.returncode:
        raise RuntimeError(f'Notebook 執行失敗，見 {log}\n{log.read_text()[-1200:]}')


def cached_scores(version):
    """Align OOF rows by ID once. Never fit a classifier to OOF validation labels."""
    from evaluate import load_s3
    from external import predict_external
    data, labels, p3 = load_s3()
    margins = None
    if version != 's3':
        with np.load(ROOT / 'local/g10_external.npz', allow_pickle=False) as state:
            margins = predict_external(data.text.tolist(), state, labels)
    features = None
    if version in STYLE_VERSIONS:
        from relative_style import style_inputs
        features = style_inputs(POOL, data.text, data.text.tolist(), margins, labels)
    if version in QWEN_VERSIONS:
        from evaluate_v5 import read_features
        features = np.column_stack((features, read_features(ROOT/'local/g10_qwen_features.csv', data.id)))
    return pd.Index(data.id), labels, p3, margins, features


def replay(version, inputs, output, cache):
    from calibrate import corrected_log_scores
    from joint import infer_groups, scale, soft_group, votes
    ids, labels, p3, margins, features = cache
    test = pd.read_csv(inputs / 'test.csv', dtype=str)
    valid_idx = ids.get_indexer(test.id)
    if (valid_idx < 0).any():
        raise ValueError('測試 ID 與快取不符')
    scores = p3[valid_idx]
    if version != 's3':
        scores = votes(scores, margins[valid_idx])['blend']
        if version == 'v3' or version in STYLE_VERSIONS:
            train = pd.read_csv(inputs / 'train.csv', dtype=str)
            train_idx = ids.get_indexer(train.id)
            if (train_idx < 0).any():
                raise ValueError('訓練 ID 與快取不符')
            if version == 'v3':
                corrected = corrected_log_scores(margins[train_idx], train.model.to_numpy(),
                                                  margins[valid_idx], labels)
                scores = (scores + scale(corrected)) / 2
        texts = test.text.tolist()
        if version in STYLE_VERSIONS:
            from relative_style import fit_style, style_scores, content_vectors
            models = fit_style(features[train_idx], train.model.to_numpy(),
                               train.prompt_id.to_numpy(), labels)
            base_scores = scores
            if version in ('v9','v9word'):
                from v9 import fit_v9_views, predict_v9
                views = fit_v9_views(train.text.tolist(), train.prompt_id.to_numpy(), confirm_chars=version=='v9')
                scores = predict_v9(models, features[valid_idx], base_scores, texts, views)
            elif version == 'v8':
                from matching import dual_match
                scores = dual_match(models, features[valid_idx], base_scores, texts)
            else:
                scores = style_scores(models, features[valid_idx], base_scores,
                                      content_vectors(texts), infer_groups(texts))
            if version == 'v7':
                from v7 import cluster_v7, scores_v7
                other = scores_v7(models, None, features[valid_idx], base_scores, cluster_v7(test.text.tolist()))
                scores = (scores + other)/2
        else:
            scores = soft_group(scores, infer_groups(texts))
    test[['id']].assign(model=labels[scores.argmax(1)]).to_parquet(
        output / 'submission.parquet', index=False)


def validate(path, ids, labels):
    if not path.is_file():
        raise ValueError('缺少 submission.parquet')
    frame = pd.read_parquet(path)
    if list(frame.columns) != ['id', 'model'] or frame.isna().any().any():
        raise ValueError('必須依序為 id、model 兩欄，且不可有缺值')
    if not frame.id.is_unique or len(frame) != len(ids) or set(frame.id) != set(ids):
        raise ValueError('提交 ID 重複、遺漏或不符')
    if not frame.model.isin(labels).all():
        raise ValueError('含無效模型名稱')
    return frame.set_index('id').loc[ids, 'model'].to_numpy()


def grade(hidden, predictions, seed):
    prompts = np.random.default_rng(seed).permutation(sorted(hidden.prompt_id.unique()))
    public = hidden.prompt_id.isin(prompts[:round(.4 * len(prompts))]).to_numpy()
    results = {}
    for key, mask in [('all', np.ones(len(hidden), dtype=bool)), ('public', public), ('private', ~public)]:
        y = hidden.model.to_numpy()[mask]
        classes = len(set(y))
        ba = float(balanced_accuracy_score(y, predictions[mask])) if classes == 18 else None
        results[key] = dict(rows=len(y), classes=classes, ba=ba)
    return results


def simulate(version, fold, cap, seed, cache=None):
    data = pd.read_csv(DATA / 'train.csv', dtype=str)
    folds = pd.read_csv(FOLDS).set_index('prompt_id').fold
    train, hidden = holdout(data, folds, fold, cap, seed)
    runs = ROOT / 'local/simulations'
    runs.mkdir(parents=True, exist_ok=True)
    mode = 'full' if cache is None else 'fast'
    output = Path(tempfile.mkdtemp(prefix=f'{mode}-{version}-fold{fold}-', dir=runs))
    print(f'{version} fold {fold}  訓練 {len(train)} 篇，模擬測試 {len(hidden)} 篇\n{output}', flush=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp) / 'input'
        write_inputs(inputs, train, hidden)
        if cache is None:
            assets = simulation_assets(ASSETS, Path(temp) / 'c-s3-assets')
            rerun(BOOKS[version], inputs, output, assets)
        else:
            replay(version, inputs, output, cache)
    pred = validate(output / 'submission.parquet', hidden.id, train.model.unique())
    scores = grade(hidden, pred, seed)
    report = dict(version=version, mode=mode, fold=fold, cap=cap, seed=seed, train_rows=len(train),
                  seconds=round(time.monotonic()-start, 1), simulated=True, scores=scores)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('格式通過，本機模擬 BA')
    for key, result in scores.items():
        value = f"{result['ba']:.4f}" if result['ba'] is not None else '缺少類別，略過計分'
        print(f"  {key:7}  {result['rows']} 篇  {value}")
    return scores['all']['ba']


def main():
    parser = argparse.ArgumentParser(description='只在本機重跑 G10 Notebook 並計分，不會連線提交。')
    parser.add_argument('--version', choices=BOOKS, default='v4', help='選擇版本，預設 v4')
    parser.add_argument('--fast', action='store_true', help='用既有折外分數重播，不執行 Notebook')
    parser.add_argument('--fold', choices=['0', '1', '2', '3', '4', 'all'], default='0',
                        help='留出哪一折作測試，預設 0，all 依序跑五折')
    parser.add_argument('--cap', type=int, choices=range(1, 19), help='每題最多保留幾篇，預設全留')
    parser.add_argument('--seed', type=int, default=42, help='抽樣與模擬公開榜切分的種子，預設 42')
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 - 1:
        parser.error('seed 必須介於 0 和 4294967294')
    external = ROOT / 'local/g10_external.npz' if args.fast else POOL
    if args.version != 's3' and not external.is_file():
        parser.error(f'找不到 {external}，請參考 README.md 的重現步驟')
    if args.version in STYLE_VERSIONS and not POOL.is_file():
        parser.error(f'{args.version} 需要 {POOL}')
    print('快速重播，未執行 Notebook' if args.fast else '完整重跑 Notebook，進度記錄在各次的 notebook.log')
    cache = cached_scores(args.version) if args.fast else None
    indices = range(5) if args.fold == 'all' else [int(args.fold)]
    results = [simulate(args.version, i, args.cap, args.seed, cache) for i in indices]
    if len(results) > 1:
        print('部分折缺少類別，略過平均' if None in results else f'五折平均 BA = {np.mean(results):.4f}')


if __name__ == '__main__':
    main()
