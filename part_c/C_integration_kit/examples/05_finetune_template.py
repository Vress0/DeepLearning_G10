"""
範例 05：端到端 fine-tuning（例如 D 組的 LoRA）加入文體特徵的模板

本檔案**不是 D 組的模型**。標示「D 組替換」的三個地方（建立 encoder、tokenize、訓練超參數）由 D 組依自己的程式替換；
其餘部分示範對照實驗必須遵守的規則：
  1. 每個外層 fold：StyloFeaturizer 只用外層訓練集 fit。
  2. 早停／選 epoch 只看 split.es_idx（外層訓練集內、依 prompt 切出的子集），外層驗證集只在最後預測一次。
  3. T0（mode="none"）與 T1（mode="concat"）使用相同 seed、相同超參數、相同 epoch 上限，只差文體分支。
  4. 預測收進 ResultCollector，產生與 CP2 相同格式的 fold 表、OOF 預測與 bootstrap 比較。

流程測試（假的 tiny encoder＋人工語料，不需要競賽資料；不寫任何檔案）：
  .venv/bin/python examples/05_finetune_template.py --smoke
"""
import argparse
import copy

import numpy as np
import torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score

import _path
from stylo_kit import StyloFeaturizer, decode_labels, encode_labels, extract_raw
from stylo_kit.cv import iter_fold_splits, make_outer_folds
from stylo_kit.metrics import MODEL_ORDER, ResultCollector
from stylo_kit.torch_fusion import EncoderStyloClassifier, FusionHead


# ======================= D 組替換 (1)：建立 encoder，回傳 (encoder, hidden_size, pooling) =======================
def build_encoder():
    class _Out:
        def __init__(self, h):
            self.last_hidden_state = h

    class TinyEncoder(nn.Module):          # 示範用；請換成 D 組的模型（例如 AutoModel + LoRA）
        def __init__(self, vocab=4096, dim=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)

        def forward(self, input_ids, attention_mask=None):
            return _Out(self.emb(input_ids))

    return TinyEncoder(), 32, "mean"


# ======================= D 組替換 (2)：tokenize（文字 → input_ids／attention_mask）=======================
def tokenize(texts, max_len=128, vocab=4096):
    ids = torch.zeros(len(texts), max_len, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, t in enumerate(texts):
        toks = [hash(w) % (vocab - 1) + 1 for w in t.split()[:max_len]]
        ids[i, :len(toks)] = torch.tensor(toks); mask[i, :len(toks)] = 1
    return {"input_ids": ids, "attention_mask": mask}


# ======================= D 組替換 (3)：訓練超參數（兩個條件共用，事前固定）=======================
HP = dict(lr=1e-3, epochs=3, batch_size=32, stylo_hidden=64, dropout=0.1, seed=0)


def train_one(condition_mode, enc_inputs, S, y, split, device="cpu"):
    torch.manual_seed(HP["seed"])
    encoder, hidden, pooling = build_encoder()
    head = FusionHead(hidden, len(MODEL_ORDER), stylo_dim=0 if condition_mode == "none" else S.shape[1],
                      mode=condition_mode, stylo_hidden=HP["stylo_hidden"], dropout=HP["dropout"])
    model = EncoderStyloClassifier(encoder, head, pooling=pooling).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HP["lr"])
    St = torch.as_tensor(S); Y = torch.as_tensor(y)
    gen = torch.Generator().manual_seed(HP["seed"])

    def predict(idx):
        model.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(idx), 256):
                b = torch.as_tensor(idx[i:i + 256])
                out.append(model(enc_inputs["input_ids"][b], enc_inputs["attention_mask"][b],
                                 stylo=None if condition_mode == "none" else St[b]).argmax(1))
        return torch.cat(out).numpy()

    best, best_state = -1, None
    for epoch in range(HP["epochs"]):
        model.train()
        perm = torch.as_tensor(split.fit_idx)[torch.randperm(len(split.fit_idx), generator=gen)]
        for i in range(0, len(perm), HP["batch_size"]):
            b = perm[i:i + HP["batch_size"]]
            logits = model(enc_inputs["input_ids"][b], enc_inputs["attention_mask"][b],
                           stylo=None if condition_mode == "none" else St[b])
            loss = nn.functional.cross_entropy(logits, Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        es_ba = balanced_accuracy_score(y[split.es_idx], predict(split.es_idx))   # 只看外層訓練集內的 early-stopping 集
        if es_ba > best:
            best, best_state = es_ba, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return predict(split.val_idx)                                                    # 外層驗證集只預測一次


def main(df):
    texts, groups = df.text.tolist(), df.prompt_id.to_numpy()
    y = encode_labels(df.model)
    fold = make_outer_folds(groups)
    raw = extract_raw(texts)
    enc_inputs = tokenize(texts)
    rc = ResultCollector(df.model.to_numpy(), groups)
    for split in iter_fold_splits(groups, fold):
        fz = StyloFeaturizer().fit(raw.iloc[split.train_idx])      # 規則 1
        S = fz.transform(raw)
        for cond, mode in [("T0_transformer", "none"), ("T1_transformer_stylo", "concat")]:
            pred = train_one(mode, enc_inputs, S, y, split)
            rc.add(cond, split.fold, split.val_idx, decode_labels(pred))
    print(rc.summary().round(4).to_string(index=False))
    print(rc.compare("T0_transformer", "T1_transformer_stylo", n_boot=200))
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not args.smoke:
        raise SystemExit("這是模板：請先替換 build_encoder／tokenize／HP，再移除此行並載入 train.csv 執行。")
    import sys
    sys.path.insert(0, str(_path.KIT / "tests"))
    from conftest import synthetic_corpus
    print("SMOKE TEST：tiny encoder＋人工語料，只檢查流程；分數沒有意義，不寫檔。")
    main(synthetic_corpus(n_prompts=15))
