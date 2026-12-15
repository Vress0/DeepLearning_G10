"""Check similarity of pool passages to individual competition texts and topic centroids."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from external import POOL_SHA

ROOT = Path(__file__).resolve().parents[2]


def audit(path):
    assert sha256(path.read_bytes()).hexdigest() == POOL_SHA
    ext = pd.read_parquet(path)
    official = pd.read_csv(ROOT.parent / 'name-that-llm/train.csv')
    tf = TfidfVectorizer(stop_words='english', sublinear_tf=True, dtype=np.float32)
    full = tf.fit_transform(official.text.tolist() + ext.text.tolist())
    a, b = full[:len(official)], full[len(official):]
    codes, _ = pd.factorize(official.prompt_id)
    groups = csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    from sklearn.preprocessing import normalize
    centers = normalize(groups @ a)
    # This is a descriptive audit only. No vectors or scores are used in training.
    output = {'rows': len(ext), 'sources': int(ext.source.nunique()), 'sha256': POOL_SHA}
    for name, reference in [('document', a), ('centroid', centers)]:
        similarity = np.concatenate([(b[i:i+512] @ reference.T).max(axis=1).toarray().ravel()
                                     for i in range(0, b.shape[0], 512)])
        output[name] = {'max': float(similarity.max()), 'median': float(np.median(similarity)),
                        **{f'over_{threshold}': int((similarity > threshold).sum())
                           for threshold in (0.4, 0.6, 0.8, 0.9)}}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pool', type=Path)
    result = audit(parser.parse_args().pool)
    print(result)
    (ROOT / '01_external_data/results/pool_audit.json').write_text(json.dumps(result, indent=2) + '\n')
