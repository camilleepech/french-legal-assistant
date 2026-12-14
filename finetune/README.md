# Fine-tuning / LoRA (session 5)

Goal: check whether a small model **fine-tuned on legal Q&A grounded in sources** beats the same model with
RAG + prompting alone (better citation format, fewer refusals or hallucinations, shorter answers).
**Fine-tuning does not replace RAG.** The law changes every day, so the model must keep reading the current
articles. What we teach it is *how to use* the sources (RAFT: Retrieval-Augmented Fine-Tuning).

| Step | Where | Command |
|---|---|---|
| 1. Build the SFT dataset | VM (needs the index) + teacher LLM API | `python finetune/build_sft_dataset.py --teacher-url … --teacher-model …` |
| 2. Train QLoRA | GPU (Colab T4 is enough for 1.5B–3B) | `python finetune/train_lora.py --base Qwen/Qwen2.5-1.5B-Instruct` |
| 3. Merge adapter | GPU / any machine with ~8 GB RAM | `python finetune/merge_and_export.py …` |
| 4. Convert to GGUF + quantise | anywhere | see below |
| 5. Serve with Ollama | VM | `ollama create lexfr-ft -f Modelfile` then `LLM_MODEL=lexfr-ft` |
| 6. Evaluate | VM | `python eval/run_eval.py --models lexfr` (once with each LLM_MODEL) |

## GGUF conversion (llama.cpp)

```bash
git clone https://github.com/ggml-org/llama.cpp && pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py finetune/outputs/qwen1.5b-lexfr-merged --outtype f16 --outfile lexfr-f16.gguf
# quantise (build llama.cpp first, or use the `llama-quantize` binary from a release)
./llama.cpp/build/bin/llama-quantize lexfr-f16.gguf finetune/outputs/lexfr-q4_k_m.gguf Q4_K_M
```

## Good practice

* **No leakage**: articles in the eval *test* split are excluded from training (the script does this automatically).
* Compare the base model and the fine-tuned model under the **same** strategy (`lexfr`), the same `TOP_K` and the same test split.
* Read about 30 generated training examples before you train: teacher errors become student errors.
* Keep track of the base model, rank, learning rate, epochs, dataset size and eval scores in `docs/experiments.md`.
