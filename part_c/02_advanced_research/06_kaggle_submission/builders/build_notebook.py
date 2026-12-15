"""Build the new candidate without editing the CP3 submission."""
from pathlib import Path
import nbformat as nb

HERE = Path(__file__).resolve().parents[2]
base = HERE.parent / '01_stylometry_and_fusion/CP3/C_kaggle_submission/submission_s3_soft_voting.ipynb'
book = nb.read(base, as_version=4)
cells = book.cells
if not ('P3 = SP.s3_average' in cells[15].source and 'sub.to_parquet' in cells[19].source):
    raise RuntimeError('Check base notebook layout before rebuilding')

cells[0].source = """# Name That LLM · G10 外部語料與同題比較實驗

這是 CP3 結束後的獨立候選。保留原本的 S3 及其檢查，再以等權融合外部分類器的分數。預設啟用同題調整，容許重複標籤。需要整批無標籤的測試文字，分群會受到其他文章影響。

使用 Kaggle CPU、Internet Off，加入競賽、原本的 c-s3-assets 與 [prvsiyan 的公開語料 v1](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1)。語料由 15 個公開來源整合，保留原作者署名，採 CC BY-SA 4.0。來源及篩選過程見該資料集的 README。上游曾依官方訓練集標點統計篩選語料，相關交叉驗證屬探索結果。

參考 [Kirill Tymchishin 的同題匹配與文字特徵](https://www.kaggle.com/code/kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets)。本實驗使用自行實作的線性分類器和軟性調整。"""
cells[16].source = '## 8. S3 基底檢查（逐篇獨立性只適用於分群之前）'
cells[21].source = cells[21].source.replace('"S3 equal-weight soft voting (0.5*S1 + 0.5*S2)"',
    '"G10 external blend", "soft_groups": USE_GROUPS, "pool_sha256": POOL_SHA, "extra_seconds": extra_seconds').replace('run_log_s3.json', 'run_log_g10.json')
cells[2].source += """

USE_GROUPS = True
pool_name = 'pool_v1.parquet'
POOL = (Path(os.environ['G10_POOL']) if 'G10_POOL' in os.environ
        else find_dir([pool_name], ['/kaggle/input']) / pool_name)
"""
extra = (HERE / '01_external_data/models/external.py').read_text().split("if __name__ ==")[0].rstrip()
joint = (HERE / '03_clustering_matching/models/joint.py').read_text()
apply = """import tempfile
el = SP.timer()
with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp) / 'external.npz'
    fit_external(POOL, train.text, target)
    with np.load(target, allow_pickle=False) as state:
        margins = predict_external(test.text.tolist(), state, MODEL_ORDER)
combined = votes(P3, margins)['blend']
if USE_GROUPS:
    groups = infer_groups(test.text.tolist())
    combined = soft_group(combined, groups)
    print('推估群數', len(np.unique(groups)))
assert np.isfinite(combined).all() and not NET_ATTEMPTS
pred = decode_labels(combined.argmax(1))
extra_seconds = el()
print('外部分類及融合耗時', extra_seconds)
"""
cells[18:18] = [
    nb.v4.new_markdown_cell('## 8a. 公開語料、四種文字特徵與同題調整'),
    nb.v4.new_code_cell(extra),
    nb.v4.new_code_cell(joint),
    nb.v4.new_code_cell(apply),
]
for i, cell in enumerate(cells):
    cell.id = f'g10-{i:02d}'
    if cell.cell_type == 'code':
        cell.outputs = []
        cell.execution_count = None
        compile(cell.source, cell.id, 'exec')
nb.validate(book)
nb.write(book, HERE / '06_kaggle_submission/notebooks/g10_external_soft.ipynb')

# Keep the submitted V2 reproducible and export V3 separately.
cells[0].source = cells[0].source.replace('G10 外部語料與同題比較實驗', 'G10 V3 外部分數校正').replace(
    '再以等權融合外部分類器的分數。',
    '先以 S3 和外部分類器各半得到 V2 逐篇分數。另用官方訓練資料學習外部 18 類分數的校正，再與 V2 逐篇分數等權平均。')
cells[18].source = '## 8a. 公開語料、外部分數校正與同題調整'
cells[20].source += '\n\n' + (HERE / '01_external_data/models/calibrate.py').read_text()
cells[21].source = apply.replace('        margins = predict_external', '''        train_margins = predict_external(train.text.tolist(), state, MODEL_ORDER)
        margins = predict_external''').replace('if USE_GROUPS:', '''corrected = corrected_log_scores(train_margins, train.model.to_numpy(), margins, MODEL_ORDER)
combined = (combined + scale(corrected)) / 2
if USE_GROUPS:''')
cells[25].source = cells[25].source.replace('G10 external blend', 'G10 V3 calibrated blend')
for cell in cells:
    if cell.cell_type == 'code':
        compile(cell.source, cell.id, 'exec')
nb.validate(book)
nb.write(book, HERE / '06_kaggle_submission/notebooks/g10_v3_calibrated.ipynb')

# V4 is self-contained. Imports from the project are already embedded above.
cells[0].source = cells[0].source.replace('G10 V3 外部分數校正', 'G10 V4 同題文體比較').replace(
    '另用官方訓練資料學習外部 18 類分數的校正，再與 V2 逐篇分數等權平均。',
    '用外部分數、用詞偏好及句長等特徵學習逐篇與同題兩種分類器，依文字相似度選擇，再與 V2 逐篇分數等權平均。')
cells[18].source = '## 8a. 用詞偏好、同題相對文體與軟性調整'
relative = (HERE / '03_clustering_matching/features/relative_style.py').read_text()
cells[20].source = joint + '\n' + '\n'.join(
    line for line in relative.splitlines() if not line.startswith(('from joint import', 'from external import')))
cells[21].source = cells[21].source.split('corrected = corrected_log_scores')[0] + """texts = test.text.tolist()
features_v4 = style_inputs(POOL, train.text, train.text.tolist() + texts,
                           np.vstack((train_margins, margins)), MODEL_ORDER)
models_v4 = fit_style(features_v4[:n_tr], train.model.to_numpy(), train.prompt_id.to_numpy(), MODEL_ORDER)
groups = infer_groups(texts) if USE_GROUPS else None
vectors = content_vectors(texts) if USE_GROUPS else None
combined = style_scores(models_v4, features_v4[n_tr:], combined, vectors, groups)
""" + 'assert np.isfinite' + apply.split('assert np.isfinite')[1]
cells[25].source = cells[25].source.replace('G10 V3 calibrated blend', 'G10 V4 relative style')
for cell in cells:
    if cell.cell_type == 'code':
        compile(cell.source, cell.id, 'exec')
nb.validate(book)
nb.write(book, HERE / '06_kaggle_submission/notebooks/g10_v4_relative.ipynb')

# Use the original six Colab statistics on both training and unseen articles.
colab = nb.read(HERE / '02_qwen_features/notebooks/g10_v5_colab.ipynb', 4)
stats = next(c.source for c in colab.cells if 'def token_statistics(' in c.source)
stats = stats.split('@torch.inference_mode()\ndef measure(')[0].rstrip()
cells[0].source = cells[0].source.replace('G10 V4 同題文體比較','G10 V5 同題文體與 Qwen 六項特徵').replace(
    '使用 Kaggle CPU', '使用 Kaggle GPU').replace('與 [prvsiyan', '、[Qwen2.5 基礎模型 1.5B v1](https://www.kaggle.com/models/qwen-lm/qwen2.5/Transformers/1.5b/1) 與 [prvsiyan')
cells[0].source += '\n\n凍結 Qwen，對每篇文章的前 512 個 token 計算負對數機率的平均、標準差、第 90 百分位，平均熵及前 1、前 10 命中率。離線重算全部輸入。'
cells[18].source = '## 8a. 公開語料、Qwen 特徵與同題比較'
cells[20].source += '\n\n' + (HERE / '02_qwen_features/features/qwen_v5.py').read_text()
assert stats in cells[20].source
cells[21].source = cells[21].source.replace('models_v4 = fit_style', '''del enc, tok
qwen_start = time.monotonic()
qwen_x, qwen_run = run_qwen(train.text.tolist(), texts, os.environ.get('G10_QWEN', '/kaggle/input'))
qwen_run['seconds'] = round(time.monotonic()-qwen_start, 2)
print(qwen_run)
features_v4 = np.column_stack((features_v4, qwen_x))
models_v4 = fit_style''').replace('features_v4','features_v5').replace('models_v4','models_v5')
cells[25].source = cells[25].source.replace('"G10 V4 relative style"', '"G10 V5 Qwen", "qwen": qwen_run')
for cell in cells:
    if cell.cell_type == 'code':
        compile(cell.source, cell.id, 'exec')
nb.validate(book)
nb.write(book, HERE / '06_kaggle_submission/notebooks/g10_v5_qwen.ipynb')

# Exploratory candidate. Preserve V5 and average two independent grouping passes.
v7 = (HERE / '03_clustering_matching/models/v7.py').read_text()
cells[0].source = cells[0].source.replace('G10 V5 同題文體與 Qwen 六項特徵', 'G10 V7 雙分群與 Qwen 六項特徵')
cells[0].source += '\n\nV7 候選版分別以 V5 原分群與過濾孤立詞的分群推論，兩個機率矩陣等權平均。未啟用實驗中的類別校正器。'
cells[20].source += '\n\n' + '\n'.join(line for line in v7.splitlines()
    if not line.startswith(('from joint import', 'from relative_style import')))
cells[21].source = cells[21].source.replace(
    'combined = style_scores(models_v5, features_v5[n_tr:], combined, vectors, groups)',
    '''v5_probs = style_scores(models_v5, features_v5[n_tr:], combined, vectors, groups)
if USE_GROUPS:
    other = scores_v7(models_v5, None, features_v5[n_tr:], combined, cluster_v7(texts))
    combined = (v5_probs + other) / 2
else:
    combined = v5_probs''')
cells[25].source = cells[25].source.replace('G10 V5 Qwen', 'G10 V7 Qwen consensus')
for cell in cells:
    if cell.cell_type == 'code':
        compile(cell.source, cell.id, 'exec')
nb.validate(book)
nb.write(book, HERE / '06_kaggle_submission/notebooks/g10_v7_consensus.ipynb')
