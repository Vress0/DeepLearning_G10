"""
stylo_kit.torch_fusion — Transformer embedding 與文體特徵融合的 PyTorch 模組（不假設 D 組的模型架構）

只需要兩個輸入：
- `emb`   ：任何 encoder／decoder 產生的「整篇文章」向量，shape (B, emb_dim)。可以是凍結的預先計算 embedding，
            也可以是 fine-tuning 中的 pooled hidden state。
- `stylo` ：`StyloFeaturizer.transform()` 的輸出（已在訓練折標準化），shape (B, stylo_dim)。

對照實驗的兩個條件只差在文體分支：
- `FusionHead(mode="none")`   ：T0，Transformer only
- `FusionHead(mode="concat")` ：T1，Transformer + Stylometric（預設）
- `FusionHead(mode="gated")`  ：T2（選用），以 embedding 決定每個文體維度要用多少

`EncoderStyloClassifier` 是選用的通用包裝：只要求 `encoder(input_ids=..., attention_mask=...)` 回傳
具有 `.last_hidden_state` 的物件、tuple 或 tensor（Hugging Face AutoModel 都符合），再做 pooling 接到 FusionHead。
D 組若已有自己的 pooling／分類頭，只需要把 pooled 向量和文體向量交給 `FusionHead` 即可。
"""
from __future__ import annotations

import torch
from torch import nn


class StyloBranch(nn.Module):
    """文體特徵分支：Linear → GELU → Dropout。輸入已標準化，所以不再做正規化。"""

    def __init__(self, stylo_dim: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(stylo_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.out_dim = hidden

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class FusionHead(nn.Module):
    """分類頭。mode ∈ {"none", "concat", "gated"}。

    Parameters
    ----------
    emb_dim : embedding 維度（例如 BERT-base 768、Qwen3 的 hidden size；由 D 組模型決定）
    n_classes : 類別數（本競賽 18）
    stylo_dim : 文體向量維度（StyloFeaturizer.n_features_out_）；mode="none" 時可為 0
    modality_dropout : 訓練時以此機率把整筆樣本的文體分支歸零，降低對文體特徵的過度依賴（預設 0，不使用）
    """

    MODES = ("none", "concat", "gated")

    def __init__(self, emb_dim: int, n_classes: int, stylo_dim: int = 0, mode: str = "concat",
                 stylo_hidden: int = 64, dropout: float = 0.1, modality_dropout: float = 0.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode 必須是 {self.MODES}")
        if mode != "none" and stylo_dim <= 0:
            raise ValueError("mode 不是 'none' 時需要 stylo_dim > 0")
        self.mode, self.modality_dropout = mode, modality_dropout
        self.emb_norm = nn.LayerNorm(emb_dim)            # 不同 encoder 的 embedding 尺度差很多，先正規化
        self.drop = nn.Dropout(dropout)
        fused_dim = emb_dim
        if mode != "none":
            self.stylo = StyloBranch(stylo_dim, stylo_hidden, dropout)
            fused_dim += stylo_hidden
            if mode == "gated":
                self.gate = nn.Linear(emb_dim + stylo_hidden, stylo_hidden)
        self.classifier = nn.Linear(fused_dim, n_classes)

    def forward(self, emb: torch.Tensor, stylo: torch.Tensor | None = None) -> torch.Tensor:
        z = self.emb_norm(emb)
        if self.mode == "none":
            return self.classifier(self.drop(z))
        if stylo is None:
            raise ValueError(f"mode={self.mode} 需要 stylo 輸入")
        if stylo.shape[0] != emb.shape[0]:
            raise ValueError("emb 與 stylo 的 batch 大小不同")
        s = self.stylo(stylo.to(z.dtype))
        if self.training and self.modality_dropout > 0:
            keep = (torch.rand(s.shape[0], 1, device=s.device) >= self.modality_dropout).to(s.dtype)
            s = s * keep
        if self.mode == "gated":
            s = torch.sigmoid(self.gate(torch.cat([z, s], dim=-1))) * s
        return self.classifier(self.drop(torch.cat([z, s], dim=-1)))


def pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor | None, pooling: str = "mean") -> torch.Tensor:
    """(B, T, H) → (B, H)。pooling ∈ {"mean", "cls", "last"}。

    "last" 取每篇最後一個非 padding token（decoder 模型常用）；同時支援左側與右側 padding。
    """
    if pooling == "cls":
        return hidden[:, 0]
    if attention_mask is None:
        return hidden.mean(1) if pooling == "mean" else hidden[:, -1]
    m = attention_mask.to(hidden.dtype)
    if pooling == "mean":
        return (hidden * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1.0)
    if pooling == "last":
        if bool(attention_mask[:, -1].all()):           # 左側 padding（或沒有 padding）：最後一格就是最後一個 token
            return hidden[:, -1]
        last = attention_mask.long().sum(1) - 1        # 右側 padding
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    raise ValueError("pooling 必須是 mean／cls／last")


class EncoderStyloClassifier(nn.Module):
    """通用包裝：encoder → pooling → FusionHead。encoder 由使用者（D 組）提供，這裡不做任何假設以外的事。

    freeze_encoder=True 時 encoder 不更新（等同「凍結 embedding + 分類頭」）。
    """

    def __init__(self, encoder: nn.Module, head: FusionHead, pooling: str = "mean", freeze_encoder: bool = False):
        super().__init__()
        self.encoder, self.head, self.pooling = encoder, head, pooling
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def encode(self, input_ids, attention_mask=None, **encoder_kwargs) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **encoder_kwargs)
        if hasattr(out, "last_hidden_state"):
            hidden = out.last_hidden_state
        elif isinstance(out, (tuple, list)):
            hidden = out[0]
        else:
            hidden = out
        return pool_hidden(hidden, attention_mask, self.pooling)

    def forward(self, input_ids, attention_mask=None, stylo=None, **encoder_kwargs) -> torch.Tensor:
        emb = self.encode(input_ids, attention_mask, **encoder_kwargs)
        return self.head(emb.float(), stylo)
