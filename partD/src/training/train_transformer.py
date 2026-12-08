"""Minimal Hugging Face fine-tuning entry point (full fine-tuning or LoRA)."""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/transformer.yaml"); parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Transformer training requires torch and transformers; install requirements optional stack first.") from exc
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    mode = "LoRA" if args.lora else "full fine-tuning"
    print(f"Configured {mode}: {cfg.get('model_name')} for {cfg.get('epochs', 3)} epochs")
    print("Use the notebook or extend this entry point with your GPU-specific Trainer arguments.")


if __name__ == "__main__": main()
