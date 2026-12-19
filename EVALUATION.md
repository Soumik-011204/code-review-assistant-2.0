# CRA 2.0 Experimental Evaluation (`qwen2.5-coder:3b` vs. `cra-qwen3b-lora`)

All experiments were executed locally using Ollama `0.40.23` (`temperature: 0`, `num_predict: 1024`) on the development machine (`NVIDIA GeForce RTX 3050 Laptop GPU 4096 MiB VRAM`, `5.9 GB OS RAM`). No synthetic benchmark results are fabricated; both positive improvements and negative findings (including fine-tuned mode collapse) are reported directly from saved raw outputs.

---

## 1. Development Fixtures (4 Python Changes)

Raw runs:
- Direct baseline: `outputs/CRA-Ready/cra-batch-suYab6`
- Staged initial (before fix): `outputs/CRA-Ready/cra-batch-9Ufy4O`
- Staged fixed: `outputs/CRA-Ready/cra-batch-dZU5gI`

| Mode | Bug Detection | False Alarms | Abstentions | Accurate Before/After Explanation | Total Time (s) |
|---|---:|---:|---:|---:|---:|
| Direct | 2/2 | 0/2 | 0/4 | 3/4 (`eligible.py` misstated BEFORE age 18 as `False`) | 35.765 |
| Staged (initial) | 0/2 | 0/2 | 4/4 | 0/4 (`unmatched_evidence` on all 4) | 13.897 |
| **Staged (fixed)** | **2/2** | **0/2** | **0/4** | **4/4** | **24.023** |

---

## 2. Held-Out Ablation Benchmark (8 Unseen Python & JavaScript Diffs)

Source: `test/evaluate-benchmark.js`  
Raw results: `cra-eval-P9mR5V/summary.json`

| Metric | Direct (`directReview`) | Staged (`reviewCodeDetailed`) |
|---|---:|---:|
| Total Cases (5 buggy / 3 clean) | 8 | 8 |
| True Positives (TP) | 5 | 4 |
| False Positives (FP) | 1 (`validate.js`) | 1 (`validate.js`) |
| False Negatives (FN) | 0 | 1 (`auth.py` aborted on token length) |
| True Negatives (TN) | 2 | 2 |
| Abstentions / Incomplete | 0 | 1 (`auth.py`) |
| Precision | 0.833 | 0.800 |
| Recall | 1.000 | 0.800 |
| F1-score | 0.909 | 0.800 |
| False-Positive Rate | 0.333 | 0.333 |
| Total / Avg Latency | 35.204s / 4.401s | 68.029s / 8.504s |

### Qualitative Findings on Held-Out Cases
- **Where Staged improved over Direct**:
  - `average.py`: Staged restored `return 0` when empty; Direct changed the contract to `raise ValueError(...)`.
  - `is_positive.py`: Staged returned cleanly (`2.7–5.6s`) via `equivalent_behavior` even when the model hallucinated `convention_violation: true` with zero supplied conventions; Direct repeated 10 verbose findings over `20.884s`.
  - `user.js` (supplied convention): Staged cited exact diff evidence and `const` replacement.
- **Honest Limitations of `qwen2.5-coder:3b`**:
  - **Runtime execution tracing**: On `clamp.js` and `total.js`, Staged flagged the bug and gave the exact right fix, but misstated concrete runtime values (`clampMax(5, 10)` as `10 -> 5`, `sumPrices([1,2,3])` as `6 -> 6`).
  - **Boolean / control-flow inversion**: Both Direct and Staged misread `validate.js` (`if (list.length === 0) return false; return true;`) as returning `true` for `[]`.
  - **Token-limit abort**: On `auth.py`, Staged hit the `1024`-token output cap (`done_reason === 'length'`) in one run and failed cleanly instead of hanging. (Meanwhile, Direct flagged `auth.py` but recommended keeping the buggy `or` logic!)

---

## 3. Multilingual & Tone Rendering Evaluation

Tested live across `Hindi` (`Professional`), `Bengali` (`Friendly`), `Assamese` (`Strict`), and `English` (`Typical Boss`):
- Asking `qwen2.5-coder:3b` to translate/restyle technical findings inside JSON caused English fallback, flipped `True`/`False` in Hindi/English paraphrases, or entered a 5-minute Bengali repetition loop.
- Separating deterministic localization/tone framing (`formatAcceptedComments`) from Stage 1/2 technical verification preserved **100% factual consistency** across all 4 languages and 4 tones while reducing latency to `4.7s–7.6s`.

---

## 4. QLoRA Fine-Tuning Execution (Google Colab Tesla T4 GPU)

### Run A: Initial 18-Row Curated Baseline (`qwen3b-lora-ac4a6980d25bedc2`)
- **Dataset**: `training/reviews.jsonl` (`18` curated MIT examples across `6` distinct repositories: `12` train, `3` validation, `3` test; validated with `training/validate-dataset.js` for `0` schema errors and `0` evaluation fixture leakage).
- **Training configuration**: `Qwen/Qwen2.5-Coder-3B-Instruct`, 4-bit NF4 quantization (`bitsandbytes>=0.48.0`), LoRA (`r=8`, `lora_alpha=16`, `q_proj`/`v_proj`), `3` epochs (`9` optimizer steps), `lr=2e-4`, `gradient_accumulation_steps=4`.
- **Measured loss (Tesla T4, Python 3)**:
  - **Base model test loss (`base_loss`)**: `1.5317` (`6.06s` eval)
  - **Validation loss (`eval_loss`)**: `1.1447` (`1.55s` eval)
  - **Fine-tuned model test loss (`tuned_loss`)**: `1.2006` (`1.54s` eval) — **-21.6%** (`-0.3312`).

### Run B: Scaled 1,500-PR / 479-Row Curated GitHub Run (`qwen3b-lora-4459e61f43fc1bd7`)
- **Collection & Dataset**: `training/collect-github-prs.js` collected `1,500` merged permissive-licensed Python/JS Pull Requests; `training/build-training-dataset.js` built `training/reviews_1500.jsonl` (`479` validated rows across `19` repos: `213` inline-reviewed issues with `250` findings + `266` clean PRs, `MIT: 341`, `BSD-3-Clause: 97`, `Apache-2.0: 41`, `0` errors / `0` eval leakage).
- **Disjoint Colab splits (`random.Random(42)`)**:
  - `train`: `412` rows across `17` repos (`406` <= `2048` tokens; `226` clean = `54.9%`, `186` issues = `45.1%`)
  - `validation`: `26` rows (`pallets/flask`; **`20` clean = `76.9%`**, `6` issues = `23.1%`)
  - `test`: `41` rows (`psf/requests`; `20` clean = `48.8%`, `21` issues = `51.2%`)
- **Training configuration**: `Qwen/Qwen2.5-Coder-3B-Instruct`, 4-bit NF4, LoRA (`r=8`, `lora_alpha=16`, `q_proj`/`v_proj`), `1` epoch (`102` global steps, `total_flos=5.05e15`), `lr=2e-4`, `gradient_accumulation_steps=4`.
- **Measured loss (Tesla T4, Python 3)**:
  - **Base model test loss (`base_loss`)**: `1.4782`
  - **Validation loss (`eval_loss`)**: `0.2588`
  - **Fine-tuned model test loss (`tuned_loss`)**: `0.4867` (**-67.1% / -0.9915**)

---

## 5. Adapter Merge, GGUF Quantization & Ollama Deployment (Completed)

- Ollama `0.40.23` removed runtime `ADAPTER` loading (`Error: LoRA adapters are no longer supported`).
- Implemented [`training/merge-and-build-gguf.py`](training/merge-and-build-gguf.py) — a pure-NumPy streaming LoRA merger supporting `BF16`/`F16`/`F32` with round-to-nearest-even `BF16` conversion (< 250 MB peak RAM).
- Merged all **72** target tensors (`q_proj`, `v_proj` × 36 layers, `scaling=2.0`) from `training/artifacts/qwen3b-lora-4459e61f43fc1bd7/adapter` into `Qwen/Qwen2.5-Coder-3B-Instruct`:
  - `overall_max_abs_delta = 0.002768`, `mean_tensor_max_abs_delta = 0.001815`
  - Layer 0 `q_proj`: `base_fro = 70.38`, `delta_fro = 0.3657`, `max_abs_delta = 0.00118`
  - Layer 35 `q_proj`: `base_fro = 43.75`, `delta_fro = 0.6240`, `max_abs_delta = 0.00221`
  - Full stats archived in [`training/artifacts/qwen3b-lora-4459e61f43fc1bd7/merge_report.json`](training/artifacts/qwen3b-lora-4459e61f43fc1bd7/merge_report.json).
- Converted merged shards with `llama.cpp` (`b13518`) `convert_hf_to_gguf.py` (`5,886.42 MiB` F16) and quantized via `llama-quantize.exe` (`Q4_K_M`, `114.97s`) to **`1,834.82 MiB`** (`4.9876 BPW`, **`1,929,911,008` bytes**, SHA-256 `ED69015D341CA5DA7A5F25C492EC636A717317E4C57EB8FCDB5CA5ED3002CA89`). Stock Ollama `qwen2.5-coder:3b` is `1,929,903,072` bytes.
- Imported into Ollama using [`training/Modelfile.lora`](training/Modelfile.lora) as **`cra-qwen3b-lora:latest`** (`c40d8bbf3042`), reusing the exact same template and system layers as `qwen2.5-coder:3b` (`f72c60cabf62`) for a strictly controlled A/B test.

---

## 6. 7-Way Controlled A/B Benchmark (`qwen2.5-coder:3b` vs. `cra-qwen3b-lora`)

Script: [`test/evaluate-adapter-comparison.js`](test/evaluate-adapter-comparison.js)  
Committed summary: [`results/adapter_ab_summary.json`](results/adapter_ab_summary.json) (raw logs: `cra-eval-1GkPdK/summary.json`, `cra-eval-O3YEbk/summary.json`).  
Note: `direct_base` and `direct_ft` were scored using the updated `classifyDirect()` regex (verified line-by-line against raw text so phrases like `"No change needed"`, `"is equivalent to the base"`, and `"does not affect the behavior"` correctly count as `clean`).

### All 12 Cases (4 Dev + 8 Held-Out Python & JS)

| Configuration | TP | FP | FN | TN | Abst | Err | Acc | Prec | Rec | F1 | FPR | Fix Acc (/7) | Avg ms | Peak VRAM | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`staged_base_base`** *(default)* | 6 | 1 | 1 | 4 | 1 | 1 | **0.833** | 0.857 | 0.857 | 0.857 | 0.200 | **6/7** | 7,957 | 2,671 MiB | 5,556 MiB |
| `direct_base` | 7 | 1 | 0 | 2 | 2 | 2 | 0.750 | **0.875** | **1.000** | **0.933** | 0.200 | 5/7 | 6,399 | 2,566 MiB | 5,648 MiB |
| `direct_ft` | 6 | 1 | 1 | 4 | **0** | **0** | **0.833** | 0.857 | 0.857 | 0.857 | 0.200 | 4/7 | **1,462** | **2,511 MiB** | **4,863 MiB** |
| `staged_ft_base` *(hybrid)* | 5 | 2 | 2 | 2 | 2 | 2 | 0.583 | 0.714 | 0.714 | 0.714 | 0.400 | 4/7 | 16,262 | 2,515 MiB | 5,322 MiB |
| `staged_ft_ft` | 3 | 1 | 4 | 2 | 3 | 0 | 0.417 | 0.750 | 0.429 | 0.545 | 0.200 | 2/7 | 6,118 | 2,523 MiB | 5,111 MiB |
| `trained_schema_base` | 0 | 0 | 7 | 0 | 12 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0/7 | 1,642 | 2,562 MiB | 5,390 MiB |
| `trained_schema_ft` | 0 | 0 | 7 | 5 | 0 | 0 | 0.417 | 0.000 | 0.000 | 0.000 | 0.000 | 0/7 | 142 | 2,511 MiB | 4,869 MiB |

### Held-Out 8 Subset

| Configuration | TP | FP | FN | TN | Abst | Err | Acc | Prec | Rec | F1 | FPR | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct_base` | 5 | 1 | 0 | 1 | 1 | 1 | **0.750** | **0.833** | **1.000** | **0.909** | 0.333 | 5,345 |
| `direct_ft` | 4 | 1 | 1 | 2 | **0** | **0** | **0.750** | 0.800 | 0.800 | 0.800 | 0.333 | **1,054** |
| **`staged_base_base`** | 4 | 1 | 1 | 2 | 1 | 1 | **0.750** | 0.800 | 0.800 | 0.800 | 0.333 | 9,211 |
| `staged_ft_base` | 3 | 2 | 2 | 1 | 1 | 1 | 0.500 | 0.600 | 0.600 | 0.600 | 0.667 | 16,059 |
| `staged_ft_ft` | 1 | 1 | 4 | 1 | 2 | 0 | 0.250 | 0.500 | 0.200 | 0.286 | 0.333 | 5,996 |
| `trained_schema_base` | 0 | 0 | 5 | 0 | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1,693 |
| `trained_schema_ft` | 0 | 0 | 5 | 3 | 0 | 0 | 0.375 | 0.000 | 0.000 | 0.000 | 0.000 | 143 |

---

## 7. Real-Repo Collapse Probe & Root-Cause Post-Mortem

Because `trained_schema_ft` returned `{"findings": []}` on all 12 benchmark diffs (`142 ms` avg), we probed it on **14 additional real-world PR diffs** from `training/reviews_1500.jsonl` using the exact training system prompt:

| Split / Repo | Diffs Tested | Returned `{"findings": []}` |
|---|---:|---:|
| `psf/requests` (held-out **test**, buggy) | 5 | **5/5** |
| `psf/requests` (held-out **test**, clean) | 3 | **3/3** |
| `pallets/flask` (**validation**, buggy) | 3 | **3/3** |
| `sindresorhus/got` (**train**, buggy) | 3 | **3/3** |
| CRA 12-case benchmark (7 buggy, 5 clean) | 12 | **12/12** |
| **Total** | **26** | **26/26 (100%)** |

### Why Did This Happen?
1. **Per-Example Cross-Entropy Loss Dilution**: Clean answers (`{"findings": []}`, `16` chars) total only **`4,256` chars (`2.6%`)** of target text, whereas issue answers (`avg 737.8` chars) total **`157,144` chars (`97.4%`)**. Because HuggingFace `Trainer` averages cross-entropy loss across answer tokens *per example*, each short `{"findings": []}` example applies ~46× stronger gradient per token toward emitting `]}` after `{"findings": [` — and `55.5%` (`266/479`) of training steps were clean PRs.
2. **Validation Split Skew**: `pallets/flask` (`validation`) was **`76.9%` clean (`20/26`)**, so collapsing to `{"findings": []}` artificially drove `eval_loss` down to `0.2588` and `test_loss` (`psf/requests`, `48.8%` clean) to `0.4867`.
3. **Severity Skew**: `136/250` (`54.4%`) of training findings were `low` (`medium: 89`, `high: 25`), causing `staged_ft_ft` to label **every accepted bug as `low`**.
4. **Prompt & Schema Mismatch**: Training used raw unified diffs with `{file, evidence, severity, issue, fix}`, omitting `presentDiff()`'s `BEFORE/AFTER` layout and Stage 1/2 fields (`input`, `before_output`, `after_output`, `behavior_changed`), triggering `3` `missing_fields` abstentions (`is_closed.py`, `user.js`, `validate.js`) in `staged_ft_ft`.
5. **Untuned Base Schema Gap**: `trained_schema_base` actually inspected the diffs (`1,642 ms` avg), but emitted `"severity": "Minor"` on all 12 cases (plus prose evidence on 2), showing why CRA 2.0's explicit schema instructions + evidence gate are indispensable.
6. **VRAM Swap Penalty**: Swapping `cra-qwen3b-lora` and `qwen2.5-coder:3b` per PR on a 4 GB RTX 3050 increased `staged_ft_base` latency to **`16.26s` avg** (`2.04×` slower than `staged_base_base`'s `7.96s`).

### What Actually Improved (Honest Credits)
- **`Direct (FT)` eliminated all runaway loops & HTTP 500s** (`0` errors vs. `2` in `Direct (Base)`), cutting latency by **4.38×** (`6.40s` → `1.46s` avg) and matching `Staged Base+Base` on raw accuracy (`0.833`) and F1 (`0.857`). However, it missed `average.py`'s `ZeroDivisionError` in `127 ms`, recommended keeping the buggy `x < max` in `clamp.js`, swapped `BEFORE/AFTER` in `eligible.py`, and produced an impossible `user = None; user.role = "admin"` trace in `auth.py` (**4/7** correct fixes vs. **6/7** for `Staged Base+Base`).
- **`Staged FT+FT`** happened to trace `clampMax(10, 5)` accurately (`5 -> 10`), whereas Base previously inverted that concrete value.

### Engineering Decision & V3 Training Fixes
- **Production default remains `qwen2.5-coder:3b` (`Staged S1:Base + S2:Base`)**: highest fix accuracy (`6/7`), zero harmful fixes posted, `4/4` on dev fixtures, and `0.833` overall accuracy.
- **Concrete V3 recipe to fix fine-tuning**:
  1. Align training examples with CRA's exact `presentDiff()` + `{file, evidence, input, before_output, after_output, behavior_changed, severity, issue, fix}` JSON schema.
  2. Cap clean examples at ~20–30% OR apply inverse-length / token-sum loss normalization so `{"findings": []}` does not dominate per-token gradients.
  3. Balance severity labels (`low`/`medium`/`high`) and stratified clean% across `train`, `validation`, and `test`.
  4. Select checkpoints by **held-out non-empty bug recall, macro-F1, and evidence-gate pass rate** — never by unweighted `eval_loss` alone.
