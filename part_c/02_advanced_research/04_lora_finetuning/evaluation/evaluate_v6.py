"""Check a V6 archive without loading model weights, then compare on the same held-out prompts."""
import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from build_v6 import INPUT, ROOT
from evaluate import load_s3, paired
from v6_lora import BASE, REV, EPOCHS, SEED, LENGTH


def read_run(path, data, labels, *, t4=False):
    with ZipFile(path) as z:
        meta = json.loads(z.read('run.json'))
        expected = dict(base=BASE, revision=REV, labels=list(labels), seed=SEED, epochs=EPOCHS,
                        max_length=LENGTH, input_sha256=sha256(INPUT.read_bytes()).hexdigest())
        if t4:
            expected.update(method='qlora_nf4_fp16', double_quant=True, batch=1, effective=16, fold=1)
        elif 'method' in meta:
            raise ValueError('原版 LoRA 不可混入其他方法。T4 版請用 check_t4.command')
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError('版本、標籤順序或輸入檔不符')
        if sha256(z.read('adapter_model.safetensors')).hexdigest() != meta['adapter_sha256']:
            raise ValueError('權重檔核對失敗')
        probs = pd.read_csv(io.BytesIO(z.read('oof.csv')), dtype={'id':str})
    fold = meta['fold']
    if type(fold) is not int or fold not in range(5):
        raise ValueError('驗證折號錯誤')
    valid = data[data.fold == fold]
    if (list(probs.columns) != ['id', *labels] or not probs.id.is_unique
            or set(probs.id) != set(valid.id)):
        raise ValueError('預測 ID 或欄位與指定驗證折不符')
    p = probs.set_index('id').loc[valid.id].to_numpy(dtype=float)
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            and np.allclose(p.sum(1), 1, atol=1e-5)):
        raise ValueError('預測機率錯誤')
    return fold, p


def compare(path):
    from simulate_submission import cached_scores
    from evaluate_v5 import read_features
    from joint import infer_groups, votes, scale, soft_group
    from scipy.special import softmax
    from relative_style import fit_style, style_scores, content_vectors
    data, labels, _ = load_s3()
    fold, p6 = read_run(path, data, labels)
    train, valid = data[data.fold != fold], data[data.fold == fold]
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    ids, order, p3, margins, v4 = cached_scores('v4')
    assert ids.equals(pd.Index(data.id)) and np.array_equal(labels, order)
    base = votes(p3, margins)['blend']
    texts = valid.text.tolist()
    vectors, groups = content_vectors(texts), infer_groups(texts)
    candidates = {'V4':v4}
    features = ROOT/'local/g10_qwen_features.csv'
    if features.exists():
        candidates['V5'] = np.column_stack((v4, read_features(features, data.id)))

    def ba(p):
        return balanced_accuracy_score(valid.model, labels[p.argmax(1)])

    # Secondary exploratory check: use the existing V2 text-only adjustment
    # before interpolation. Never use prompt IDs or validation labels here.
    adjusted = softmax(soft_group(scale(np.log(p6.clip(1e-12))), groups), axis=1)
    predictions = pd.DataFrame({'V6': labels[p6.argmax(1)],
                                'V6_group': labels[adjusted.argmax(1)]}, index=valid.index)
    pairs = [('V6', 'V6_group')]
    rows = []
    for name, x in candidates.items():
        models = fit_style(x[train.index], train.model.to_numpy(), train.prompt_id.to_numpy(), labels)
        p = style_scores(models, x[valid.index], base[valid.index], vectors, groups)
        blend = .8*p + .2*p6
        predictions[name] = labels[p.argmax(1)]
        predictions[name + '_blend'] = labels[blend.argmax(1)]
        predictions[name + '_group_blend'] = labels[(.8*p + .2*adjusted).argmax(1)]
        pairs.extend([(name, name + '_blend'), (name, name + '_group_blend')])
        rows.append(dict(fold=fold, baseline=name, grouped_ba=ba(p), v6_solo_ba=ba(p6),
                         blend_ba=ba(blend), delta=ba(blend)-ba(p)))
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False))
    result.to_csv(path.with_suffix('.comparison.csv'), index=False)
    hits = predictions.eq(valid.model, axis=0)
    recall = hits.groupby(valid.model).mean()
    recall['V6_count'] = predictions.V6.value_counts().reindex(recall.index, fill_value=0)
    recall['support'] = valid.model.value_counts()
    recall.to_csv(path.with_suffix('.recall.csv'), float_format='%.8f')
    stats = paired(valid, predictions, pairs)
    stats['rescued'] = [int((~hits[a] & hits[b]).sum()) for a,b in pairs]
    stats['lost'] = [int((hits[a] & ~hits[b]).sum()) for a,b in pairs]
    stats.to_csv(path.with_suffix('.paired.csv'), index=False, float_format='%.8f')
    print(stats.round(5).to_string(index=False))
    print('Correct', hits.sum().to_dict())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip', type=Path)
    compare(parser.parse_args().zip)
