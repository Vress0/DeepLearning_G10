"""
範例 03：PyTorch 融合模組的用法（隨機張量示範，不是實驗結果）

    .venv/bin/python examples/03_torch_fusion_demo.py

A. 只有分類頭：D 組自己產生 pooled embedding（任何 encoder 都可以），再交給 FusionHead。
B. 通用包裝：EncoderStyloClassifier(encoder, head, pooling)。這裡用一個假的 encoder 示範介面；
   實際使用時把它換成 D 組的模型（例如 Hugging Face 的 AutoModel），本套件不假設其架構。
"""
import torch
from torch import nn

import _path  # noqa: F401
from stylo_kit.torch_fusion import EncoderStyloClassifier, FusionHead

torch.manual_seed(0)
B, EMB_DIM, STYLO_DIM, N_CLASSES = 8, 768, 119, 18     # EMB_DIM／STYLO_DIM 實際由 D 的模型與 StyloFeaturizer 決定

# ---- A. 分類頭 ----
emb = torch.randn(B, EMB_DIM)               # ← D 組模型的 pooled 向量
stylo = torch.randn(B, STYLO_DIM)           # ← StyloFeaturizer.transform(...) 的輸出
labels = torch.randint(0, N_CLASSES, (B,))
t0 = FusionHead(EMB_DIM, N_CLASSES, mode="none")                          # Transformer only
t1 = FusionHead(EMB_DIM, N_CLASSES, stylo_dim=STYLO_DIM, mode="concat")   # Transformer + Stylometric
for name, head in [("T0 none", t0), ("T1 concat", t1)]:
    logits = head(emb, stylo)
    loss = nn.functional.cross_entropy(logits, labels)
    loss.backward()
    n = sum(p.numel() for p in head.parameters())
    print(f"{name:10s} logits {tuple(logits.shape)}  參數 {n:,}  loss {loss.item():.3f}（隨機資料）")


# ---- B. 通用包裝（假的 encoder，只示範介面）----
class _Out:
    def __init__(self, h):
        self.last_hidden_state = h


class TinyEncoder(nn.Module):
    """示範用：Embedding + 1 層 TransformerEncoder。實際請換成 D 組的模型。"""

    def __init__(self, vocab=1000, dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.layer = nn.TransformerEncoderLayer(dim, nhead=4, batch_first=True)

    def forward(self, input_ids, attention_mask=None):
        pad = None if attention_mask is None else attention_mask == 0
        return _Out(self.layer(self.emb(input_ids), src_key_padding_mask=pad))


model = EncoderStyloClassifier(TinyEncoder(), FusionHead(64, N_CLASSES, stylo_dim=STYLO_DIM, mode="concat"),
                               pooling="mean")
ids = torch.randint(0, 1000, (B, 32)); mask = torch.ones_like(ids); mask[:, 20:] = 0
print("EncoderStyloClassifier logits:", tuple(model(ids, mask, stylo=stylo).shape))

# 若 D 組使用 Hugging Face（僅示意，未執行；模型名稱由 D 組決定）：
#   from transformers import AutoModel
#   enc = AutoModel.from_pretrained(D_MODEL_PATH)
#   model = EncoderStyloClassifier(enc, FusionHead(enc.config.hidden_size, 18, stylo_dim, "concat"), pooling="last")
