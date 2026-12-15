"""Check notebook prediction and output cells against the held-out scores, offline."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import time

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import PRIV, PUB, align, inputs, require, validate_split, write, digest
from simulate_submission import BOOKS, cached_scores, validate, replay, write_inputs
from build_v9 import build
from joint import votes


def main():
    ds=inputs()
    cache=cached_scores('v9')
    ids,labels,p3,margins,x=cache
    require(ids.equals(pd.Index(ds.d.id)) and np.array_equal(labels,ds.labels),'OOF order')
    base=votes(p3,margins)['blend']
    history=align(pd.read_csv(PRIV/'v9_predictions.csv',dtype={'id':str}),ds.d.id).reset_index(drop=True)
    rows=[]
    for version,key in [('v9','V9'),('v9word','Word')]:
        book=nbformat.read(BOOKS[version],4)
        require(book==build(version=='v9'),'rebuild before testing')
        scope={}
        for cell in [19,20]:
            exec(book.cells[cell].source,scope)
        code=book.cells[21].source
        tail=code[code.index('models_v5 ='):code.index('extra_seconds =')]
        for f,g in ds.d.groupby('fold'):
            rng=np.random.default_rng(910+f)
            t=rng.permutation(np.flatnonzero(ds.d.fold!=f))
            v=rng.permutation(g.index)
            validate_split(ds,t,v)
            train=ds.d.iloc[t].drop(columns='fold').reset_index(drop=True)
            hidden=ds.d.iloc[v].reset_index(drop=True)
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                out=root/'notebook'
                fast=root/'fast'
                out.mkdir()
                fast.mkdir()
                write_inputs(root/'input',train,hidden)
                test=pd.read_csv(root/'input/test.csv',dtype=str)
                require(list(test)==['id','text'],'hidden schema')
                scope.update(train=train,test=test,texts=test.text.tolist(),combined=base[v],
                    features_v5=x[np.r_[t,v]],n_tr=len(t),n_te=len(v),USE_GROUPS=True,
                    MODEL_ORDER=labels,decode_labels=lambda y:labels[y],NET_ATTEMPTS=[],
                    COMP_DIR=root/'input',OUT_DIR=out)
                start=time.perf_counter()
                exec(tail,scope)
                with redirect_stdout(StringIO()):
                    exec(book.cells[23].source,scope)
                seconds=time.perf_counter()-start
                pred=validate(out/'submission.parquet',test.id,labels)
                replay(version,root/'input',fast,cache)
                simulated=validate(fast/'submission.parquet',test.id,labels)
                expected=history[key].iloc[v].to_numpy()
                np.testing.assert_array_equal(expected,pred)
                np.testing.assert_array_equal(simulated,pred)
                rows.append(dict(version=version,fold=f,rows=len(v),match=int((pred==expected).sum()),
                    ba=ba(hidden.model,pred),tail_s=seconds,notebook_sha256=digest(BOOKS[version])))
                print(version,'fold',f,'matched',len(v),flush=True)
    write(pd.DataFrame(rows),PUB/'v9_verification.csv')


if __name__=='__main__':
    main()
