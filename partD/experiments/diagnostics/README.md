# Phase 3 diagnostic scripts

These small scripts were used to check CUDA forward/backward steps, PEFT/LoRA optimizer setup, and learning-rate behavior before the full experiments. They are retained for reference, but are not required by the baseline, training, evaluation, or report commands.

- `phase3_gpu_smoke.py`: one small CUDA full-fine-tuning optimizer step.
- `phase3_lora_smoke.py`: one small CUDA LoRA optimizer step and trainable-parameter check.
- `phase3_lora_lr_diag.py`: short learning-rate diagnostic on a few training examples.
