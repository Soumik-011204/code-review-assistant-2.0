# QLoRA Fine-Tuning, Merge & Deployment Guide (`CRA 2.0`)

## Why Google Colab for Training (Not Local RTX 3050 4 GB)
On a consumer laptop (`RTX 3050 Laptop GPU`, `4096 MiB` VRAM, `5.9 GB` RAM), 4-bit QLoRA training on `Qwen/Qwen2.5-Coder-3B-Instruct` hits memory limits. Run **QLoRA training** on **Google Colab (T4 15 GB GPU)**, then **merge & quantize locally** using our pure-NumPy streaming merger (`< 250 MB` RAM peak) and `llama.cpp`.

> **Important (Ollama 0.40+):** Runtime `ADAPTER` loading was removed in Ollama (`Error: LoRA adapters are no longer supported`). Always merge the LoRA adapter into the base weights and quantize to `Q4_K_M` GGUF before running `ollama create`.

---

## Step 1: Collect, Curate & Validate Licensed PR Reviews
```bash
node training/collect-github-prs.js owner/repo1 owner/repo2 owner/repo3 --limit 20
node training/build-training-dataset.js
node training/validate-dataset.js training/reviews_1500.jsonl
```
Verified on `training/reviews_1500.jsonl`: `479` rows across `19` permissive-licensed repos (`MIT`, `BSD-3-Clause`, `Apache-2.0`), `0` schema errors, `0` near-duplicates, `0` eval fixture leakage.

---

## Step 2: Train QLoRA Adapter on Google Colab T4
1. Upload `reviews_1500.jsonl` (or `reviews.jsonl`) to Colab `/content/` or `MyDrive/CRA/reviews.jsonl`.
2. Open `training/CRA-QLoRA.ipynb` (`Runtime -> Change runtime type -> T4 GPU`) and run all cells.
3. Save the resulting adapter folder (`adapter_config.json`, `adapter_model.safetensors`, `metrics.json`) locally.

---

## Step 3: Stream-Merge, Quantize to `Q4_K_M`, & Import into Ollama
Using prebuilt `llama-quantize` (`llama.cpp` release `b13518`+), `convert_hf_to_gguf.py`, and the base `Qwen/Qwen2.5-Coder-3B-Instruct` shards:

```bash
# 1. Pure-NumPy tensor-by-tensor LoRA merge (< 250 MB RAM, preserves BF16/F16)
python training/merge-and-build-gguf.py \
  --base-dir /path/to/Qwen2.5-Coder-3B-Instruct \
  --adapter-dir training/artifacts/qwen3b-lora-4459e61f43fc1bd7/adapter \
  --out-dir /path/to/merged \
  --delete-base-shards

# 2. Convert merged HF model -> GGUF F16 -> Q4_K_M
python /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/merged \
  --outfile qwen3b-cra-f16.gguf --outtype f16
/path/to/llama-quantize qwen3b-cra-f16.gguf qwen3b-cra-q4_k_m.gguf Q4_K_M

# 3. Import into Ollama using the exact qwen2.5-coder:3b template for fair A/B tests
ollama create cra-qwen3b-lora -f training/Modelfile.lora
```

---

## Step 4: Run Controlled 7-Way A/B Benchmark (Do Not Trust Loss Alone!)
```bash
npm run eval:adapter
```
Or target specific configs:
```bash
node test/evaluate-adapter-comparison.js --only=staged_base_base,staged_ft_base,staged_ft_ft,direct_base,direct_ft,trained_schema_base,trained_schema_ft
```

### Key Lesson from Run 2 (`qwen3b-lora-4459e61f43fc1bd7`)
Although Run 2 reduced held-out test loss by **`-67.1%`** (`1.4782 -> 0.4867`) and validation loss to `0.2588`, downstream A/B evaluation exposed **100% empty-array mode collapse (`26/26` diffs returned `{"findings": []}`)** under the training prompt due to per-example cross-entropy loss dilution (`16`-char clean answers = `2.6%` of target chars yet `55.5%` of gradient updates) and a `76.9%` clean validation split (`pallets/flask`).

See [`EVALUATION.md`](../EVALUATION.md) and [`results/adapter_ab_summary.json`](../results/adapter_ab_summary.json) for full metrics and the **V3 training checklist** (align schema with `presentDiff` + `before_output`/`after_output`, weight loss per token or cap clean ratio, balance severities, and checkpoint on non-empty recall/macro-F1).
