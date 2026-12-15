import numpy as np
import torch
from torch.nn import functional as F
from mac_contrast import contrast, training_blocks, EPOCHS, TEMP, PROMPTS


def test_whole_prompts_per_epoch():
    prompt = np.repeat(np.arange(16), 18)[:-1]
    blocks = list(training_blocks(prompt,42))
    assert len(blocks)==2*EPOCHS
    for i in range(0,len(blocks),2):
        a,b=blocks[i:i+2]
        assert len(set(prompt[a]))==PROMPTS
        assert set(prompt[a]).isdisjoint(prompt[b])
        assert np.array_equal(np.sort(np.concatenate([a,b])),np.arange(len(prompt)))


def test_supcon_excludes_anchor_and_matches_explicit_reference():
    x=torch.randn(7,5,generator=torch.Generator().manual_seed(4),requires_grad=True)
    y=torch.tensor([0,1,1,2,0,0,2])
    loss=contrast(x,y)
    z=F.normalize(x,dim=1)
    expected=[]
    for i in range(len(y)):
        keep=torch.arange(len(y))!=i
        values=F.log_softmax((z[keep]@z[i])/TEMP,dim=0)
        expected.append(-values[y[keep]==y[i]].mean())
    torch.testing.assert_close(loss,torch.stack(expected).mean())
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    assert contrast(x,torch.arange(len(x))).item()==0
