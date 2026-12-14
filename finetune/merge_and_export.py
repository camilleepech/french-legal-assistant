"""Merge a LoRA adapter into its base model (fp16) so it can be converted to GGUF for Ollama.

    python finetune/merge_and_export.py --base Qwen/Qwen2.5-1.5B-Instruct \\
        --adapter finetune/outputs/qwen1.5b-lexfr --out finetune/outputs/qwen1.5b-lexfr-merged
"""

from __future__ import annotations

import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
    print(f"Merged model written to {args.out}")


if __name__ == "__main__":
    main()
