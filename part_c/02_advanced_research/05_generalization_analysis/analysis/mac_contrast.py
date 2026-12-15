"""Paired MPS experiment on cached article features, with prompt-disjoint folds."""
from time import perf_counter
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score as ba

from inputs import PRIV, PUB, SEEDS, inputs, validate_split, require, write
from curves import scale_train
from evaluate import paired

EPOCHS = 12
PROMPTS = 8
COEF = .1
TEMP = .1


def training_blocks(prompts, seed):
    """Each article appears once per epoch. Use whole training prompts in random order."""
    unique, inverse = np.unique(prompts, return_inverse=True)
    require(len(unique) % PROMPTS == 0, 'Incomplete prompt batch')
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        for pack in rng.permutation(len(unique)).reshape(-1, PROMPTS):
            yield np.concatenate([members[i] for i in pack])


def contrast(h, y):
    """Average log probability of the other articles from each anchor's writer."""
    z = F.normalize(h, dim=1)
    similarity = (z @ z.T) / TEMP
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    same = (y[:, None] == y[None, :]) & ~eye
    logp = F.log_softmax(similarity.masked_fill(eye, -1e4), dim=1)
    count = same.sum(1).float()
    return -((logp * same).sum(1) / count.clamp_min(1)).sum() / (count > 0).float().sum().clamp_min(1)


def features(ds, t, v):
    blocks = [scale_train(ds.blocks[key], t, v) for key in ('122', 'R', 'q')]
    return [np.column_stack([style, emb*np.sqrt(122/768), q]).astype('float32')
            for style, emb, q in zip(*blocks)]


def train(x, y, val, plan, seed, alpha):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.LayerNorm(256), nn.GELU(),
                        nn.Dropout(.25), nn.Linear(256, 18)).to(x.device)
    before = net[0].weight.detach().clone()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    for rows in plan:
        opt.zero_grad(set_to_none=True)
        h = net[:3](x[rows])
        target = y[rows]
        loss = F.cross_entropy(net[3:](h), target)
        if alpha:
            loss = loss + alpha*contrast(h, target)
        loss.backward()
        opt.step()
    net.eval()
    with torch.inference_mode():
        p = net(val).softmax(1).cpu().numpy()
        change = float((net[0].weight - before).abs().max().cpu())
    require(np.isfinite(change) and change > 0 and np.isfinite(p).all()
            and np.allclose(p.sum(1), 1, atol=1e-5), 'Model or posterior failed checks')
    return p, change


def run():
    require(torch.backends.mps.is_available() and os.getenv('PYTORCH_ENABLE_MPS_FALLBACK') == '0',
            'Run via run_contrast.command with Apple GPU enabled')
    ds = inputs()
    with np.load(PRIV/'v9_oof.npz', allow_pickle=False) as p:
        require(np.array_equal(p['ids'], ds.d.id) and np.array_equal(p['labels'], ds.labels),
                'V9 prediction order mismatch')
        baselines = {'V9_Word':p['Word'], 'Row':p['Row']}
    print('MPS GPU / PyTorch', torch.__version__, 'seeds', SEEDS, flush=True)
    start = perf_counter()
    out = {k:np.full((len(SEEDS),len(ds.d),18), np.nan) for k in ('CE','SupCon')}
    timings = []
    for f, valid in ds.d.groupby('fold'):
        t, v = np.flatnonzero(ds.d.fold!=f), valid.index.to_numpy()
        validate_split(ds, t, v)
        require(len(set(ds.groups[t]))==120 and len(set(ds.groups[v]))==30, 'Prompt count')
        x, val = [torch.from_numpy(a).to('mps') for a in features(ds,t,v)]
        y = torch.as_tensor(ds.y[t], dtype=torch.long, device='mps')
        for j, seed in enumerate(SEEDS):
            plan = [torch.from_numpy(idx).to('mps') for idx in training_blocks(ds.groups[t],seed)]
            for k, alpha in [('CE',0.),('SupCon',COEF)]:
                tick = perf_counter()
                probs, change = train(x,y,val,plan,seed,alpha)
                out[k][j,v] = probs
                timings.append(dict(fold=f,seed=seed,method=k,device=x.device.type,
                                    steps=len(plan),max_change=change,seconds=perf_counter()-tick,
                                    ba=ba(ds.y[v],probs.argmax(1))))
        print(f'Fold {f} done. Elapsed {perf_counter()-start:.1f}s', flush=True)
    require(all(np.isfinite(p).all() for p in out.values()), 'Incomplete validation coverage')
    # Average across seeds; never choose a seed or tune the blend on validation labels.
    probs = {k:p.mean(axis=0) for k,p in out.items()}
    for key, ref in baselines.items():
        probs[key] = ref
        for k in out:
            probs[key+'_'+k] = .8*ref + .2*probs[k]
    pred = pd.DataFrame({k:ds.labels[p.argmax(1)] for k,p in probs.items()})
    scores = pd.DataFrame([dict(fold=f,rows=len(g),
        **{k:ba(g.model, pred.loc[g.index,k]) for k in pred}) for f,g in ds.d.groupby('fold')])
    pairs = [('CE','SupCon')]
    for key in baselines:
        pairs.extend([(key,key+'_CE'),(key,key+'_SupCon'),(key+'_CE',key+'_SupCon')])
    stats = paired(ds.d,pred,pairs)
    hits = pred.eq(ds.d.model,axis=0)
    stats['rescued'] = [int((~hits[a] & hits[b]).sum()) for a,b in pairs]
    stats['lost'] = [int((hits[a] & ~hits[b]).sum()) for a,b in pairs]
    stats['folds_improved'] = [int((scores[b]>scores[a]).sum()) for a,b in pairs]
    history = pd.read_csv(PUB/'v9_models.csv').set_index('model')
    for key, old in [('V9_Word','Word'),('Row','Row')]:
        np.testing.assert_allclose(scores[key],history.loc[old,[f'fold_{i}' for i in range(5)]].astype(float),atol=1e-8)
    np.savez_compressed(PRIV/'mac_contrast_oof.npz',ids=ds.d.id.to_numpy(str),
                        labels=ds.labels.astype(str),seeds=SEEDS,**out)
    write(pd.DataFrame(timings),PUB/'mac_contrast_runs.csv')
    write(scores,PUB/'mac_contrast_folds.csv')
    write(stats,PUB/'mac_contrast_paired.csv')
    print('五折平均 BA (%)')
    print((scores[list(pred)].mean()*100).round(3).to_string())
    print(stats.round(5).to_string(index=False))
    print(f'Completed in {perf_counter()-start:.1f}s. Results: {PUB}/mac_contrast_*.csv')


if __name__=='__main__':
    run()
