"""Build an offline V9 notebook without modifying any earlier submission."""
import ast
from pathlib import Path
import nbformat as nb

ROOT=Path(__file__).resolve().parents[2]
TARGET=ROOT/'06_kaggle_submission/notebooks/g10_v9_agreement.ipynb'
WORD_TARGET=ROOT/'06_kaggle_submission/notebooks/g10_v9_word.ipynb'


def standalone(source,remove=(),local_modules=()):
    lines=source.splitlines()
    for node in ast.parse(source).body:
        if ((isinstance(node,ast.FunctionDef) and node.name in remove) or
            (isinstance(node,ast.ImportFrom) and node.module in local_modules)):
            lines[node.lineno-1:node.end_lineno]=['']*(node.end_lineno-node.lineno+1)
    return '\n'.join(lines).strip()


def build(confirm_chars=True):
    book=nb.read(ROOT/'06_kaggle_submission/notebooks/g10_v8_matching.ipynb',4)
    c=book.cells
    original='combined = dual_match(models_v5, features_v5[n_tr:], combined, texts, USE_GROUPS)'
    assert original in c[21].source and 'V8 用兩種' in c[0].source
    c[0].source=c[0].source.split('V8 用兩種')[0].replace('G10 V8 雙分群與軟性匹配','G10 V9 詞彙和字元交叉確認')
    c[0].source+='''V9 先依詞彙相似度找出候選題組，再用字元四連片段確認群組內的關係。兩套 IDF 和字元門檻由訓練折估計。逐字相同的文章共用一個位置。弱群回到逐篇分數，其餘群組使用允許作者重複的軟匹配。測試時只用文章內容及分類器輸出，無須題號、標籤或其他離線預測檔。'''
    c[18].source='## 8a. 公開語料、凍結 Qwen 1.5B、詞彙和字元交叉確認'
    c[20].source=standalone(c[20].source,remove={
        'infer_groups','content_vectors','soft_group','soft_capacity','style_scores','cluster_v7',
        'calibrators','scores_v7','dual_match'})
    c[20].source+='\n\n'+standalone((ROOT/'03_clustering_matching/models/v9.py').read_text(),local_modules={'matching','relative_style'})
    c[21].source=c[21].source.replace(original,
        """views_v9 = fit_v9_views(train.text.tolist(), train.prompt_id.to_numpy()) if USE_GROUPS else None
combined = predict_v9(models_v5, features_v5[n_tr:], combined, texts, views_v9, USE_GROUPS)""")
    c[25].source=c[25].source.replace('G10 V8 dual soft matching','G10 V9 agreement')
    c[25].source=c[25].source.replace('"soft_groups": USE_GROUPS,',
        '"soft_groups": USE_GROUPS, "character_cutoff": views_v9[2] if USE_GROUPS else None,')
    if not confirm_chars:
        c[0].source=c[0].source.split('V9 先依')[0].replace('V9 詞彙和字元交叉確認','V9 Word 詞彙分群與軟匹配')
        c[0].source+='''V9 Word 使用雜湊詞頻及僅用訓練資料估計的 IDF。依文章相似度分群後進行軟匹配，允許不完整題組及作者重複。弱群回到逐篇分數，完全相同的文章共用一個位置。'''
        c[18].source='## 8a. 公開語料、凍結 Qwen 1.5B、詞彙分群與軟匹配'
        c[21].source=c[21].source.replace('train.prompt_id.to_numpy()) if USE_GROUPS',
                                         'train.prompt_id.to_numpy(), confirm_chars=False) if USE_GROUPS')
        assert 'confirm_chars=False' in c[21].source
        c[25].source=c[25].source.replace('G10 V9 agreement','G10 V9 Word')
    for cell in c:
        if cell.cell_type=='code':
            assert not cell.outputs and cell.execution_count is None
            compile(cell.source,cell.id,'exec')
    nb.validate(book)
    return book


if __name__=='__main__':
    for path,confirm in [(TARGET,True),(WORD_TARGET,False)]:
        nb.write(build(confirm),path)
        print(path.name)
