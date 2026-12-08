import pytest
import torch
from torch import nn

from stylo_kit.torch_fusion import EncoderStyloClassifier, FusionHead, pool_hidden


@pytest.mark.parametrize("mode", ["none", "concat", "gated"])
def test_head_shapes_and_backward(mode):
    torch.manual_seed(0)
    head = FusionHead(emb_dim=32, n_classes=18, stylo_dim=0 if mode == "none" else 119, mode=mode)
    e, s = torch.randn(4, 32), torch.randn(4, 119)
    out = head(e, None if mode == "none" else s)
    assert out.shape == (4, 18)
    out.sum().backward()
    assert head.classifier.weight.grad is not None


def test_none_mode_ignores_stylo_and_concat_requires_it():
    head = FusionHead(16, 18, mode="none").eval()
    e = torch.randn(3, 16)
    assert torch.equal(head(e), head(e, torch.randn(3, 5)))
    with pytest.raises(ValueError):
        FusionHead(16, 18, stylo_dim=5, mode="concat")(e)
    with pytest.raises(ValueError):
        FusionHead(16, 18, stylo_dim=0, mode="concat")


def test_stylo_changes_concat_output_and_modality_dropout_only_in_train():
    torch.manual_seed(0)
    head = FusionHead(16, 18, stylo_dim=8, mode="concat", modality_dropout=0.5).eval()
    e, s = torch.randn(3, 16), torch.randn(3, 8)
    assert not torch.allclose(head(e, s), head(e, torch.zeros_like(s)))
    assert torch.equal(head(e, s), head(e, s))          # eval 時沒有隨機性


def test_pooling_left_and_right_padding():
    h = torch.arange(2 * 4 * 1, dtype=torch.float32).reshape(2, 4, 1)
    right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
    assert pool_hidden(h, right, "last").squeeze(-1).tolist() == [2.0, 5.0]
    assert pool_hidden(h, left, "last").squeeze(-1).tolist() == [3.0, 7.0]
    assert pool_hidden(h, right, "mean").squeeze(-1).tolist() == [1.0, 4.5]
    assert pool_hidden(h, right, "cls").squeeze(-1).tolist() == [0.0, 4.0]


class _Out:
    def __init__(self, h):
        self.last_hidden_state = h


class DummyEncoder(nn.Module):
    """測試用的假 encoder（不是任何組員的模型）：Embedding → 回傳具有 last_hidden_state 的物件。"""

    def __init__(self, vocab=50, dim=12):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, input_ids, attention_mask=None):
        return _Out(self.emb(input_ids))


@pytest.mark.parametrize("pooling", ["mean", "cls", "last"])
def test_encoder_wrapper(pooling):
    torch.manual_seed(0)
    model = EncoderStyloClassifier(DummyEncoder(), FusionHead(12, 18, stylo_dim=7, mode="concat"), pooling=pooling)
    ids = torch.randint(0, 50, (3, 6)); mask = torch.ones_like(ids); mask[0, 4:] = 0
    out = model(ids, mask, stylo=torch.randn(3, 7))
    assert out.shape == (3, 18)
    out.sum().backward()
    assert model.encoder.emb.weight.grad is not None


def test_freeze_encoder():
    model = EncoderStyloClassifier(DummyEncoder(), FusionHead(12, 18, mode="none"), freeze_encoder=True)
    assert not any(p.requires_grad for p in model.encoder.parameters())
