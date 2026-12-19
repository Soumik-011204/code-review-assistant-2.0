# CRA 2.0 — Code Review Assistant with Team Memory

![Node.js](https://img.shields.io/badge/Node.js-22-339933?logo=node.js&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-0.40.23-000000)
![Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--Coder%203B%20Q4__K__M-2563EB)
![Fine--Tuning](https://img.shields.io/badge/QLoRA-Merged%20%26%20A%2FB%20Tested-0F766E)
![Tests](https://img.shields.io/badge/Offline%20Tests-Passing-059669)
![License](https://img.shields.io/badge/License-ISC-64748B)

> **A local, privacy-preserving AI Pull Request reviewer powered by Qwen2.5-Coder 3B (`Ollama`), two-stage evidence verification, human-governed MongoDB team memory, deterministic multilingual/tone formatting (`English`, `Hindi`, `Bengali`, `Assamese`), and an end-to-end QLoRA merge, quantization, and controlled A/B benchmarking pipeline.**

---

## Executive Highlights (For Reviewers & Hiring Managers)

- **End-to-End LLM Systems Engineering**: Built a complete local PR review server (signed GitHub webhooks, replay guard, per-PR lock, authenticated dashboard, MongoDB team memory with graceful offline fallback) AND a full **QLoRA → pure-NumPy streaming BF16 LoRA merge → `llama.cpp` GGUF F16 → `Q4_K_M` quantization → Ollama deployment → 7-way controlled A/B benchmark** pipeline.
- **Measured Result — Evidence Gate Beats Naive Prompting**: On 4 development fixtures, fixing multi-line evidence normalization raised staged review accuracy from **0/4 verdicts (4 abstentions)** to **4/4 accurate verdicts (0 false alarms)**. Across all 12 benchmark cases (4 dev + 8 held-out Python/JS), **`Staged Base+Base`** achieved **83.3% accuracy**, **0.857 F1**, and **6/7 correct bug fixes with 0 harmful fixes posted** (vs. Direct Base's 5/7 fixes and 2 errors/timeouts).
- **Honest ML Post-Mortem — Caught a Silent `-67.1%` Loss Collapse**: Scaling QLoRA from 18 rows to 479 rows (built from 1,500 merged GitHub PRs) dropped held-out test loss by **`-67.1%` (`1.478 → 0.487`)** and validation loss to **`0.259`**. Rather than stopping at loss metrics, merging the 72 LoRA tensors into `cra-qwen3b-lora` (`Q4_K_M`, `1,929,911,008` bytes) and running a strictly controlled A/B test revealed **100% empty-array mode collapse (`26/26` diffs returned `{"findings": []}`)** under the training prompt — driven by per-example cross-entropy loss dilution (`2.6%` target character mass vs. `55.5%` of gradient updates from 16-char clean answers). **Production default therefore stays on verified `qwen2.5-coder:3b` (`Staged Base+Base`).**
- **Low-Resource Engineering**: Designed specifically for a consumer laptop (**5.9 GB RAM**, **RTX 3050 4 GB VRAM**) using a streaming tensor-by-tensor NumPy merger (< 250 MB RAM peak) and deterministic post-verification localization so a 3B model cannot corrupt facts during Hindi/Bengali/Assamese rendering.

---

## System Architecture

![CRA 2.0 High-Level System Architecture](docs/figures/fig1_system_architecture.png)

### Two-Stage Hybrid Verification Gate

![Two-Stage Verification and Deterministic Evidence Gate](docs/figures/fig2_verification_pipeline.png)

1. **`presentDiff()`** expands unified diff hunks into explicit `BEFORE (base revision)` / `AFTER (proposed revision)` blocks so a 3B model stops mixing deleted and added lines.
2. **Stage 1 (Candidate Analysis)** proposes bugs/convention violations with a concrete `input`, `before_output`, `after_output`, quoted diff evidence, and fix.
3. **Stage 2 (Independent Verification)** re-evaluates `BEFORE` vs. `AFTER`, checks behavioral equivalence (`behavior_changed`) and convention violations (`convention_violation`), and assigns bounded severity (`low | medium | high`).
4. **7-Check Deterministic JS Gate** validates schema (`malformed_output`), required fields (`missing_fields`), diff file paths (`unknown_file_path`), normalized hunk lines (`unmatched_evidence`), severity enum (`invalid_severity`), equivalence (`equivalent_behavior`), and duplicates (`duplicate`) — keeping verified clean verdicts (`No supported issues found.`) distinct from failed verifications (`Review incomplete...`).

---

## Fine-Tuned Model Build & 7-Way Controlled A/B Benchmark

Ollama `0.40.23` removed runtime LoRA loading (`Error: LoRA adapters are no longer supported`), so the trained 479-row Colab adapter (`training/artifacts/qwen3b-lora-4459e61f43fc1bd7/adapter`) was merged offline into `Qwen/Qwen2.5-Coder-3B-Instruct` via [`training/merge-and-build-gguf.py`](training/merge-and-build-gguf.py), converted with `llama.cpp` (`b13518`), quantized to `Q4_K_M`, and imported as **`cra-qwen3b-lora:latest`** using the **exact same chat template and system prompt** as stock `qwen2.5-coder:3b`.

| Build Metadata | Verified Value |
|---|---|
| Adapter | `training/artifacts/qwen3b-lora-4459e61f43fc1bd7/adapter` (`r=8`, `alpha=16`, `scaling=2.0`) |
| Merged Tensors | `72` (`q_proj`, `v_proj` across 36 layers, `BF16` preserved via round-to-nearest-even) |
| Weight Delta Verification | `overall_max_abs_delta = 0.002768`, `mean_tensor_max_abs_delta = 0.001815` ([`merge_report.json`](training/artifacts/qwen3b-lora-4459e61f43fc1bd7/merge_report.json)) |
| GGUF F16 → Q4_K_M | `5,886.42 MiB` → `1,834.82 MiB` (`4.9876 BPW`, `1,929,911,008` bytes; stock base is `1,929,903,072` bytes) |
| SHA-256 (`Q4_K_M`) | `ED69015D341CA5DA7A5F25C492EC636A717317E4C57EB8FCDB5CA5ED3002CA89` |
| Ollama Model IDs | Base: `qwen2.5-coder:3b` (`f72c60cabf62`) · Fine-tuned: `cra-qwen3b-lora:latest` (`c40d8bbf3042`) |

### Controlled 12-Case Benchmark (4 Dev + 8 Held-Out Python & JS)

Raw summary: [`results/adapter_ab_summary.json`](results/adapter_ab_summary.json) · Hardware: `RTX 3050 Laptop 4 GB VRAM`, `5.9 GB OS RAM`, `temperature=0`, `num_predict=1024`.

| Configuration | TP | FP | FN | TN | Abst | Err | Acc (12) | Prec | Rec | F1 (12) | F1 (HO-8) | Fix Acc (/7) | Avg Time | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Staged S1:Base + S2:Base`** *(default)* | 6 | 1 | 1 | 4 | 1 | 1 | **0.833** | 0.857 | 0.857 | 0.857 | 0.800 | **6/7** | 7.96s | 2,671 MiB |
| `Direct (Base)` | 7 | 1 | 0 | 2 | 2 | 2 | 0.750 | **0.875** | **1.000** | **0.933** | **0.909** | 5/7 | 6.40s | 2,566 MiB |
| `Direct (Fine-Tuned)` | 6 | 1 | 1 | 4 | **0** | **0** | **0.833** | 0.857 | 0.857 | 0.857 | 0.800 | 4/7 | **1.46s** | **2,511 MiB** |
| `Staged S1:FT + S2:Base` *(hybrid)* | 5 | 2 | 2 | 2 | 2 | 2 | 0.583 | 0.714 | 0.714 | 0.714 | 0.600 | 4/7 | 16.26s | 2,515 MiB |
| `Staged S1:FT + S2:FT` | 3 | 1 | 4 | 2 | 3 | 0 | 0.417 | 0.750 | 0.429 | 0.545 | 0.286 | 2/7 | 6.12s | 2,523 MiB |
| `Trained-Schema JSON (Base)` | 0 | 0 | 7 | 0 | 12 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0/7 | 1.64s | 2,562 MiB |
| `Trained-Schema JSON (FT)` | 0 | 0 | 7 | 5 | 0 | 0 | 0.417 | 0.000 | 0.000 | 0.000 | 0.000 | 0/7 | 0.14s | 2,511 MiB |

![7-Way Controlled A/B Benchmark](docs/figures/fig3_7way_ab_benchmark.png)

### Post-Mortem: Why `-67.1%` Test Loss Collapsed to Empty JSON

![QLoRA Loss vs Empty-Array Mode Collapse](docs/figures/fig4_loss_vs_collapse.png)

- **Loss vs. Behavior**: Under the exact training prompt, `cra-qwen3b-lora` returned **`{"findings": []}` on 26/26 tested diffs** — including `12/12` CRA benchmark diffs, `5/5` real held-out `psf/requests` buggy PRs, `3/3` clean `psf/requests` PRs, `3/3` validation `pallets/flask` buggy PRs, and `3/3` **training-split** `sindresorhus/got` buggy PRs.
- **Gradient Dilution Math**: In `training/reviews_1500.jsonl` (`479` rows across `19` repos), clean PRs (`{"findings": []}`, `16 chars`) make up only **`2.6%` of target characters** (`4,256 / 161,400`), yet drive **`55.5%` of gradient updates** (`266 / 479`) under per-example mean cross-entropy loss — applying ~46× stronger gradient per token toward closing `{"findings": []}` immediately. Meanwhile, the validation split (`pallets/flask`) was **`76.9%` clean (`20/26`)**, artificially depressing `eval_loss` to `0.2588`.
- **Two Additional Side Effects Observed**:
  1. **Severity Collapse**: `54.4%` (`136/250`) of training findings were labeled `low`, causing `Staged FT+FT` to downgrade every accepted bug to `low`.
  2. **Schema Drift & VRAM Thrash**: Training omitted `input`, `before_output`, `after_output`, and `behavior_changed`, causing `3` `missing_fields` abstentions in `Staged FT+FT`; swapping FT/Base on a 4 GB GPU made `Staged FT+Base` **2.04× slower** (`16.26s` vs `7.96s`).
- **One Positive Signal**: `Direct (FT)` ran **4.38× faster** than `Direct (Base)` (`1.46s` vs `6.40s`) with **0 errors/timeouts**, proving short-output calibration works — *just not at the expense of recall (`average.py` missed in `127 ms`) and fix safety (`clamp.js` suggested keeping `x < max`).*

> **Next Step (V3 Training Recipe)**: Align training JSON with CRA's `presentDiff` + `before_output`/`after_output` schema, weight loss per token / oversample buggy PRs (20–30% clean cap), balance severities, use cosine LR + multi-epoch training, and select checkpoints by **non-empty bug recall & macro-F1** instead of unweighted `eval_loss`.

---

## Core Features

- **Local Open-Weight Inference**: `qwen2.5-coder:3b` via Ollama (`http://127.0.0.1:11434/api/chat`), optional per-stage overrides (`CRA_STAGE1_MODEL` / `CRA_STAGE2_MODEL`), `num_predict: 1024`, `180s` timeout, transient `5xx` retry.
- **Human-Governed Team Memory**: Extracted PR conventions start as `suggested` in MongoDB Atlas and require admin approval (`approved`/`rejected`/`deprecated`) before injection into reviews (optional semantic ranking via `CRA_EMBED_MODEL`). Includes a 5-second graceful offline fallback so live AI PR reviews keep working even if MongoDB Atlas is unreachable.
- **Multilingual & Tone Presentation**: `English`, `Hindi`, `Bengali`, `Assamese` × `Professional`, `Friendly`, `Strict`, `Typical Boss` rendered deterministically around verified findings (eliminating Bengali repetition loops and Hindi fact flips seen with in-model translation).
- **Security Hardening**: Timing-safe `rawBody` HMAC-SHA256 webhook verification, `1mb` JSON limit, `x-github-delivery` replay cache (`1000`), per-PR concurrency lock, and fail-closed `CRA_ADMIN_TOKEN` bearer auth across all read/admin APIs.
- **Admin Dashboard & Verification X-Ray**: `/dashboard.html` provides metrics, convention lifecycle governance, repo language/tone settings, and an interactive Live Diff Playground showing Stage 1, Stage 2, and Gate decisions.

---

## Project Structure

```text
.
├── docs/figures/              # README & report diagrams / benchmark charts (PNG)
├── public/dashboard.html      # Authenticated CRA 2.0 dashboard & Verification X-Ray
├── results/
│   └── adapter_ab_summary.json # Committed 7-way A/B benchmark & collapse probe JSON
├── src/
│   ├── server.js              # Express entrypoint (1MB cap, rawBody, static UI)
│   ├── db.js                  # MongoDB Atlas connection with 5s offline fallback
│   ├── github.js              # Octokit PR diff fetcher & comment poster
│   ├── ai.js                  # Ollama client, per-stage model overrides, evidence gate, l10n
│   ├── patterns.js            # Convention extraction & approved/semantic lookup
│   ├── models/                # Mongoose schemas: Review, Pattern, Settings
│   └── routes/                # webhook.js (HMAC/replay/lock) & api.js (Bearer auth)
├── test/
│   ├── baseline-offline.js    # Pattern tests + in-process signed webhook test
│   ├── test-diagnostics.js    # All rejection codes, retry, Git metadata/deleted-file tests
│   ├── test-security-api.js   # Auth, replay cache, and PR concurrency guard tests
│   ├── review-batch.js        # 4-fixture Direct vs Staged diagnostic runner
│   ├── evaluate-benchmark.js  # 8-case held-out Direct vs Staged ablation runner
│   └── evaluate-adapter-comparison.js # 7-way Base vs Fine-Tuned benchmark runner
├── training/
│   ├── collect-github-prs.js  # Paginated permissive-license PR collector
│   ├── build-training-dataset.js # Balanced JSONL dataset builder
│   ├── validate-dataset.js    # Schema, license, repo-split & eval-leakage validator
│   ├── CRA-QLoRA.ipynb        # Google Colab T4 4-bit NF4 QLoRA notebook
│   ├── merge-and-build-gguf.py # Pure-NumPy streaming low-RAM LoRA merger
│   ├── Modelfile.lora         # Ollama Modelfile matching stock qwen2.5-coder:3b template
│   ├── reviews_1500.jsonl     # 479-row balanced dataset (19 repos, 0 validation errors)
│   └── artifacts/             # Saved LoRA adapter configs, metrics & merge_report.json
├── CRA_2.0_Project_Report.docx # Formatted B.Tech CSE Final Year Project Report (JEC/ASTU)
├── EVALUATION.md              # Full experimental log & post-mortem
├── PROJECT_REPORT.md          # Markdown version of the project report
├── COMPARISON.md · BASELINE.md · PROGRESS.md · DEVELOPMENT_PLAN.md
└── package.json
```

*(Large binary weights `*.safetensors`, `*.gguf`, `tokenizer.json`, raw PR scrape dumps, and `.env` are gitignored to keep the repository lightweight and secret-free.)*

---

## Quickstart & Reproducibility

```bash
# 1. Install dependencies & pull the default local model
npm ci
ollama pull qwen2.5-coder:3b

# 2. Configure .env (copy from .env.example)
#    PORT, MONGODB_URI, GITHUB_TOKEN, GITHUB_WEBHOOK_SECRET, CRA_ADMIN_TOKEN, CRA_MODEL

# 3. Start the server (dashboard at http://localhost:3000/dashboard.html)
npm start

# 4. Run all offline tests (no MongoDB or Ollama required)
npm run test:offline
node training/validate-dataset.js training/reviews_1500.jsonl

# 5. Reproduce the merged fine-tuned Ollama model (low-RAM streaming merger)
python training/merge-and-build-gguf.py \
  --base-dir /path/to/Qwen2.5-Coder-3B-Instruct \
  --adapter-dir training/artifacts/qwen3b-lora-4459e61f43fc1bd7/adapter \
  --out-dir /path/to/merged --delete-base-shards
python /path/to/llama.cpp/convert_hf_to_gguf.py /path/to/merged --outfile qwen3b-cra-f16.gguf --outtype f16
/path/to/llama-quantize qwen3b-cra-f16.gguf qwen3b-cra-q4_k_m.gguf Q4_K_M
ollama create cra-qwen3b-lora -f training/Modelfile.lora

# 6. Run live benchmarks (requires Ollama)
npm run eval:benchmark
npm run eval:adapter
```

*Optional hybrid routing:* set `CRA_STAGE1_MODEL` and `CRA_STAGE2_MODEL` in `.env` (both default to `CRA_MODEL`, i.e., `qwen2.5-coder:3b`).

---

## Documentation

- **Full Experimental Evaluation & Post-Mortem**: [`EVALUATION.md`](EVALUATION.md)
- **Formatted Final-Year Report (`.docx`, JEC / ASTU)**: [`CRA_2.0_Project_Report.docx`](CRA_2.0_Project_Report.docx)
- **Markdown Project Report**: [`PROJECT_REPORT.md`](PROJECT_REPORT.md)
- **Fine-Tuning & Export Guide**: [`training/README.md`](training/README.md)
- **Verified Benchmark JSON**: [`results/adapter_ab_summary.json`](results/adapter_ab_summary.json)

---

*Built by **Soumik Sarkar** (`Soumik-011204`) — Department of Computer Science & Engineering, Jorhat Engineering College (Assam Science and Technology University), December 2026.*
