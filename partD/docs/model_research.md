# Transformer model research notes

| Family | Strength | Cost | Suggested use |
|---|---|---:|---|
| DeBERTa-v3-small | Strong encoder baseline, stable classification head | Moderate | First full fine-tune |
| ModernBERT-base | Long context and efficient attention | Moderate/high | Long prompts |
| Qwen3 decoder | Strong instruction/style prior | High | Frozen embeddings or LoRA |

Use mean pooling with an attention mask for frozen embeddings. For fine-tuning, report model name, tokenizer, maximum length, learning rate, batch size, scheduler, warmup, weight decay, seed, training time and GPU memory. Compare all Transformer results against the grouped TF-IDF baseline using balanced accuracy.
