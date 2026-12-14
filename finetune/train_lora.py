"""QLoRA fine-tuning of a small instruct model on the LexFR SFT dataset.

Needs a GPU (Google Colab T4 / school GPU server): the Proxmox CPU VM cannot train in reasonable time.

    pip install -e ".[finetune]"
    python finetune/train_lora.py --base Qwen/Qwen2.5-1.5B-Instruct --data data/processed/sft --out finetune/outputs/qwen1.5b-lexfr

Then merge + convert to GGUF and serve it with Ollama on the VM — see finetune/README.md.
"""

from __future__ import annotations

import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--data", default="data/processed/sft")
    p.add_argument("--out", default="finetune/outputs/lexfr-lora")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--no-4bit", action="store_true", help="plain LoRA instead of QLoRA")
    p.add_argument("--assistant-only-loss", action="store_true",
                   help="train on answers only (needs a chat template with {% generation %} markers)")
    args = p.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base)
    quant = None
    if not args.no_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=quant, device_map="auto",
                                                 torch_dtype="auto")

    ds = load_dataset("json", data_files={"train": f"{args.data}/train.jsonl", "validation": f"{args.data}/val.jsonl"})
    ds = ds.remove_columns([c for c in ds["train"].column_names if c != "messages"])

    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        max_length=args.max_len,
        assistant_only_loss=args.assistant_only_loss,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["validation"],
                         peft_config=lora, processing_class=tok)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"LoRA adapter saved to {args.out}")


if __name__ == "__main__":
    main()
