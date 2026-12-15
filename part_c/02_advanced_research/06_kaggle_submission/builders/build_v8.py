"""Derive an independent, offline Kaggle candidate from the unchanged V7 notebook."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parents[2]


def build():
    book = nb.read(ROOT/'06_kaggle_submission/notebooks/g10_v7_consensus.ipynb',4)
    c = book.cells
    assert 'V7 候選版' in c[0].source and 'groups = infer_groups(texts)' in c[21].source
    c[0].source = c[0].source.split('V7 候選版')[0].replace(
        'G10 V7 雙分群與 Qwen 六項特徵','G10 V8 雙分群與軟性匹配')
    c[0].source += """V8 用兩種文字相似度分群，對每個題組估計各篇文章屬於各模型的機率，再平均兩份機率。若其他文章對某個模型有更強的證據，就降低本篇選到該模型的機率。每篇保留一條不受限制的分支，先驗權重為 1%，因此允許重複模型和不完整題組。用 20 輪訊息傳遞近似計算，沒有使用測試題號或標籤。"""
    c[18].source = '## 8a. 公開語料、凍結 Qwen 1.5B、雙分群及軟性匹配'
    module = (ROOT/'03_clustering_matching/models/matching.py').read_text()
    c[20].source += '\n\n'+'\n'.join(line for line in module.splitlines()
        if not line.startswith(('from relative_style import','from v7 import','from joint import')))
    first,rest = c[21].source.split('groups = infer_groups(texts)',1)
    c[21].source = first+"""combined = dual_match(models_v5, features_v5[n_tr:], combined, texts, USE_GROUPS)
assert combined.shape == (n_te, len(MODEL_ORDER))
assert (combined >= 0).all() and np.allclose(combined.sum(1), 1)
assert np.isfinite""" + rest.split('assert np.isfinite',1)[1]
    c[25].source = c[25].source.replace('G10 V7 Qwen consensus','G10 V8 dual soft matching')
    for cell in c:
        if cell.cell_type=='code':
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source,cell.id,'exec')
    nb.validate(book)
    return book


if __name__=='__main__':
    nb.write(build(),ROOT/'06_kaggle_submission/notebooks/g10_v8_matching.ipynb')
