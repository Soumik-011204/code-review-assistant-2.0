# CRA 2.0: An Intelligent Multilingual Code Review Assistant with Persistent Team Memory, Hybrid LLM Verification, and Parameter-Efficient Fine-Tuning

## Final Year B.E. Project Report

**Submitted in partial fulfillment of the requirements for the degree of**  
**Bachelor of Engineering in Computer Science & Engineering**

**Submitted by:** Soumik Sarkar (`Soumik-011204`)  
**Roll Number:** `[Your Roll Number]`  
**Semester:** 7th Semester  
**Department:** Department of Computer Science & Engineering  
**Institution:** Jorhat Engineering College (JEC), Jorhat, Assam  
**Supervisor:** `[Supervisor Name, Designation, Dept. of CSE]`  
**Date:** December 2026  
**Repository:** `https://github.com/Soumik-011204/code-review-assistant`

---

## Abstract

Manual Pull Request (PR) reviews consume significant developer time and often suffer from inconsistent standards and lost institutional memory. While cloud-based AI code review bots automate basic feedback, they are stateless, incur recurring API costs, raise source-code privacy concerns, and frequently repeat generic advice or hallucinate unsupported claims. **CRA 2.0 (Code Review Assistant with Team Memory)** addresses these gaps by pairing a locally hosted open-weight coding model (**Qwen2.5-Coder 3B Instruct** served via Ollama) with a **two-stage hybrid verification pipeline**, **human-governed MongoDB team memory**, **multilingual and tone-controlled presentation** (English, Hindi, Bengali, Assamese), and **parameter-efficient QLoRA fine-tuning**.

To prevent unverified hallucinations and false positives common in small 3B-parameter models, CRA 2.0 separates candidate generation (Stage 1) from independent behavioral verification (Stage 2) and enforces a deterministic validation gate checking file paths, diff hunk line evidence, required fields, severity bounds, behavioral equivalence, and deduplication. A diagnostic runner records per-finding accept/reject reasons (`malformed_output`, `missing_fields`, `unknown_file_path`, `unmatched_evidence`, `invalid_severity`, `equivalent_behavior`, `duplicate`), distinguishing verified clean reviews from failed verifications (`Review incomplete`). Experimental evaluation demonstrates that resolving multi-line scaffold evidence mismatches improved staged accuracy on four development fixtures from **0/4 verdicts (4/4 abstentions)** to **4/4 accurate verdicts (0 false alarms in 24.023s)**. Scaled 4-bit NF4 QLoRA fine-tuning on a Google Colab Tesla T4 GPU (`479` rows built from `1,500` merged permissive-licensed PRs across `19` repos) reduced held-out test cross-entropy loss from **1.4782** to **0.4867** (**-67.1%**, validation loss `0.2588`). Merging all **72** LoRA tensors via a pure-NumPy streaming merger (`training/merge-and-build-gguf.py`), quantizing with `llama.cpp` `b13518` to `Q4_K_M` (`1,929,911,008` bytes), and running a strictly controlled **7-way A/B benchmark** in Ollama `0.40.23` (`qwen2.5-coder:3b` vs. `cra-qwen3b-lora`) exposed a critical negative finding: under the training prompt, the fine-tuned model suffered **100% empty-array mode collapse (`26/26` tested diffs returned `{"findings": []}`)** caused by per-example cross-entropy loss dilution (`2.6%` of target chars vs. `55.5%` of gradient updates from 16-char clean answers) and a `76.9%` clean validation split (`pallets/flask`). Consequently, **`Staged Base+Base` (`qwen2.5-coder:3b`) remains the production default** (`0.833` accuracy, `0.857` F1, `6/7` correct fixes, `0` harmful fixes posted).

---

## Table of Contents

1. [Introduction & Problem Statement](#1-introduction--problem-statement)
2. [Project Objectives](#2-project-objectives)
3. [System Architecture](#3-system-architecture)
4. [Methodology & Hybrid Verification Pipeline](#4-methodology--hybrid-verification-pipeline)
5. [Team Memory, Multilingual Support, & Dashboard](#5-team-memory-multilingual-support--dashboard)
6. [Security & Reliability Engineering](#6-security--reliability-engineering)
7. [QLoRA Fine-Tuning & Dataset Pipeline](#7-qlora-fine-tuning--dataset-pipeline)
8. [Experimental Evaluation & Results](#8-experimental-evaluation--results)
9. [Technology Stack](#9-technology-stack)
10. [Limitations & Future Scope](#10-limitations--future-scope)
11. [Conclusion](#11-conclusion)
12. [References](#12-references)

---

## 1. Introduction & Problem Statement

Code review is a cornerstone of software quality assurance, yet small engineering teams and academic project groups face four persistent challenges:

1. **Review Latency & Reviewer Fatigue**: Manual line-by-line inspection slows down PR turnaround.
2. **Lack of Institutional Memory**: Team coding conventions (such as naming style, `const`/`let` vs. `var`, error handling guards) are repeatedly re-explained across PRs because stateless bots and humans forget prior decisions.
3. **Privacy, Cost, & Dependency on Proprietary Cloud APIs**: Sending proprietary or academic source code diffs to third-party paid APIs introduces cost and data-exposure constraints.
4. **Unreliability of Small Open-Weight Models**: Lightweight local models (`3B` parameters) that fit on student laptops (8 GB RAM, 4 GB RTX 3050 VRAM) frequently hallucinate code behavior, misstate boundary values, emit false positives on equivalent refactorings, or produce unstable output in non-English languages when prompted naively.

**CRA 2.0** solves these problems locally and transparently using open-weight local inference, deterministic evidence verification, and human-governed repository memory.

---

## 2. Project Objectives

1. **Automate GitHub PR Reviews Locally**: Receive signed GitHub PR webhooks, fetch unified diffs via Octokit, and post structured review comments using local Ollama inference (`qwen2.5-coder:3b`) without paid LLM APIs.
2. **Eliminate Hallucinations via Two-Stage Verification**: Separate candidate generation from independent before/after behavioral verification and enforce strict diff-line evidence checks.
3. **Build Governed Team Memory**: Persist PR reviews and extracted conventions in MongoDB Atlas with explicit admin lifecycle control (`suggested`, `approved`, `rejected`, `deprecated`) and optional semantic embedding retrieval (`CRA_EMBED_MODEL`).
4. **Support Multilingual & Tone-Controlled Reviews Safely**: Support English, Hindi, Bengali, and Assamese across `Professional`, `Friendly`, `Strict`, and `Typical Boss` tones without corrupting technical correctness.
5. **Harden Security & Reliability**: Enforce raw-body HMAC-SHA256 webhook verification, replay protection, PR concurrency locking, payload size limits, and bearer-token authentication for all dashboard read/admin APIs.
6. **Conduct Honest Empirical Evaluation & QLoRA Fine-Tuning**: Benchmark Direct vs. Staged inference on development and held-out diffs, validate leakage-free datasets, and execute QLoRA fine-tuning on Colab GPU.

---

## 3. System Architecture

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant GH as GitHub PR / Webhook
    participant Srv as CRA 2.0 Server (Express.js)
    participant DB as MongoDB Atlas (Memory & Settings)
    participant LLM as Local Ollama (qwen2.5-coder:3b)
    actor Admin as Reviewer / Team Lead

    Dev->>GH: Open or update Pull Request
    GH->>Srv: POST /webhook/github (HMAC-SHA256 + x-github-delivery)
    Note over Srv: Verify rawBody signature, replay cache & per-PR lock
    Srv-->>GH: 200 OK (Fast acknowledgment)
    Srv->>GH: Fetch PR unified diff (Octokit)
    Srv->>DB: Load approved patterns & repo language/tone Settings
    Srv->>LLM: Stage 1 Candidate Analysis (concrete input, BEFORE vs AFTER)
    LLM-->>Srv: Candidate JSON findings
    Srv->>LLM: Stage 2 Independent Verification (equivalence & fix check)
    LLM-->>Srv: Verified JSON findings
    Note over Srv: Evidence, File Path, Severity, Equivalence & Deduplication Gate
    Srv->>GH: Post verified review (or Clean / Incomplete verdict)
    Srv->>DB: Save Review & suggested Pattern candidates
    Admin->>Srv: Unlock Dashboard (/dashboard.html via CRA_ADMIN_TOKEN)
    Admin->>DB: Approve/reject rules & update repo language/tone
```

### Key Project Modules
- `src/server.js`: Express entrypoint with `1mb` JSON size limit, `rawBody` buffer capture, and static hosting of `public/dashboard.html`.
- `src/routes/webhook.js`: Timing-safe HMAC-SHA256 verification, `x-github-delivery` bounded replay cache (`1000` entries), PR payload validation, and per-PR in-flight concurrency guard.
- `src/routes/api.js`: `CRA_ADMIN_TOKEN`-authenticated endpoints (`GET /api/stats`, `GET /api/patterns`, `GET /api/reviews`, `GET /api/settings`, `PUT /api/admin/settings`, `PUT /api/admin/pattern/:id`).
- `src/ai.js`: Diff presentation (`presentDiff`), Ollama client with `num_predict: 1024`, `180s` timeout and transient `5xx` retry, two-stage review (`reviewCodeDetailed` / `reviewCode`), evidence normalization, equivalence filtering, and deterministic localization/tone formatting.
- `src/patterns.js`: Keyword convention extraction (`extractPatterns`), `suggested` pattern persistence, and approved/semantic retrieval (`getPatterns`).
- `src/models/`: Mongoose schemas for `Review`, `Pattern` (`status: suggested|approved|rejected|deprecated`), and `Settings` (per-repo `language` and `tone`).
- `public/dashboard.html`: Private dark/light dashboard unlocked via `CRA_ADMIN_TOKEN` (`sessionStorage`) displaying real database counts, pattern governance controls, repository settings, and PR review history.

---

## 4. Methodology & Hybrid Verification Pipeline

### 4.1 Diff Presentation (`presentDiff`)
Standard unified diff markers (`-` and `+`) frequently confuse small language models into mixing deleted and added lines. `presentDiff()` parses unified hunk ranges and expands each hunk into explicit **`BEFORE (base revision)`** and **`AFTER (proposed revision)`** blocks before passing `{ changes, conventions }` to the model.

### 4.2 Stage 1 & Stage 2 Reasoning
- **Stage 1 (Candidate Generation)**: Prompts the model to identify regressions or convention violations, pick a concrete valid input, evaluate `before_output` and `after_output`, quote diff evidence, and propose a fix preserving `BEFORE` behavior.
- **Stage 2 (Independent Verification)**: Re-evaluates `BEFORE` vs. `AFTER` on a concrete input, outputs `behavior_changed` (boolean), `convention_violation` (boolean), and `severity` (`low` | `medium` | `high`), and suppresses style-only nits when no supplied convention is violated.

### 4.3 Deterministic Evidence & Diagnostics Gate
Every returned finding passes through a deterministic verification gate in `src/ai.js`:
1. **Schema & Object Check** (`malformed_output`): Rejects non-object findings or malformed stage JSON.
2. **Required Fields Check** (`missing_fields`): Ensures non-empty strings for `file`, `evidence`, `severity`, `issue`, and (when `behavior_changed !== false`) `fix`.
3. **File Path Check** (`unknown_file_path`): Verifies `finding.file` exists among parsed `+++` diff headers.
4. **Normalized Evidence Check** (`unmatched_evidence`): `normalizeEvidenceLines()` strips `BEFORE (base revision)` / `AFTER (proposed revision)` markers, file-specific diff headers, and optional inline `BEFORE:` / `AFTER:` prefixes, requiring at least one actual code line and confirming **every** quoted code line exists in the parsed diff hunk for that file.
5. **Severity Bounds Check** (`invalid_severity`): Restricts severity to `low`, `medium`, or `high`.
6. **Behavioral Equivalence Filter** (`equivalent_behavior`): Drops findings when `behavior_changed === false` (or `before_output === after_output` without `behavior_changed === true`) unless `knownPatterns.length > 0 && convention_violation === true`.
7. **Deduplication** (`duplicate`): Deduplicates identical `[file, evidence, issue]` tuples.

Crucially, **clean verdicts remain strictly distinguishable from failed verifications**:
- If `checked.findings` is empty or all findings fail only `equivalent_behavior`, CRA returns the localized clean verdict (`No supported issues found.`).
- If any finding fails evidence/schema checks and zero findings are accepted, CRA abstains (`Review incomplete. None of the reported findings passed the evidence checks.`).
- All diagnostic traces (`candidateFindings`, `verifierFindings`, `findingDecisions`) are saved only by the local evaluation runner (`test/review-batch.js`) and never leaked into GitHub PR comments.

---

## 5. Team Memory, Multilingual Support, & Dashboard

### 5.1 Human-Governed Team Memory
To prevent AI hallucinations from poisoning future reviews ("memory contamination"), newly extracted patterns are stored with `status: 'suggested'` and are **ignored** during future PR retrieval until a team admin explicitly marks them `approved` in the dashboard. Rejected or obsolete rules (`rejected`, `deprecated`) are excluded from `getPatterns()`. When `CRA_EMBED_MODEL` is configured in Ollama, approved rules are ranked semantically via cosine similarity against the PR diff; otherwise frequency-ranked approved rules are returned safely.

### 5.2 Multilingual & Tone Control
CRA supports four languages (`English`, `Hindi`, `Bengali`, `Assamese`) and four reviewer personalities (`Professional`, `Friendly`, `Strict`, `Typical Boss`) configured per repository in `Settings`. Live experiments showed that asking `qwen2.5-coder:3b` to translate/restyle technical findings inside JSON caused English fallback, reversed `True`/`False` logic, or triggered repetitive Bengali generation loops. Therefore, technical analysis remains strictly accurate in Stage 2 while `formatAcceptedComments()` applies deterministic localized labels, severity badges, clean/incomplete banners, and tone framing—preserving **100% factual consistency across all languages and tones**.

### 5.3 Private Dashboard
`public/dashboard.html` provides:
- `CRA_ADMIN_TOKEN` lock/unlock bar stored in `sessionStorage`
- Live metrics (`Total Conventions`, `Approved Rules`, `Pending Approval`, `PRs Reviewed`, `Database` status)
- Repository review settings (`owner/repo`, `language`, `tone`)
- Pattern status filter and one-click `Approve` / `Reject` / `Deprecate` governance buttons
- Dark/light theme toggle and recent PR review history

---

## 6. Security & Reliability Engineering

| Control | Implementation | Location |
|---|---|---|
| Webhook Authenticity | HMAC-SHA256 using `rawBody` + `crypto.timingSafeEqual` | `src/server.js`, `src/routes/webhook.js` |
| Replay Protection | Bounded `1000`-entry `x-github-delivery` cache checked post-signature | `src/routes/webhook.js` |
| Concurrency Guard | Per-PR in-flight lock (`owner/repo#prNumber`) with `finally` cleanup | `src/routes/webhook.js` |
| Payload Size & JSON Safety | `express.json({ limit: '1mb' })` returning `413` / `400` | `src/server.js` |
| Private Read & Admin APIs | Constant-time `Bearer CRA_ADMIN_TOKEN` guard (`403` fail-closed) | `src/routes/api.js` |
| Prompt Injection Resistance | Untrusted-data isolation in system prompts; no execution of PR code | `src/ai.js` |
| Model Resilience | `num_predict: 1024` loop cap, `180s` abort timeout, transient `5xx` retry | `src/ai.js` |
| Credential Hygiene | Secrets excluded via `.gitignore` (`.env`, `*.safetensors`, `*.gguf`) | `.gitignore` |

---

## 7. QLoRA Fine-Tuning, Dataset Pipeline & GGUF Model Build

Because the development laptop's NVIDIA RTX 3050 Laptop GPU has **4096 MiB VRAM** and **5.9 GB OS RAM**, QLoRA training ran on **Google Colab (Tesla T4 15.6 GB GPU)** via `training/CRA-QLoRA.ipynb`, while adapter merging and GGUF quantization ran locally using a streaming pure-NumPy pipeline:

- **Dataset Collector (`training/collect-github-prs.js`)**: Fetches merged PR diffs and inline comments via Octokit while filtering repositories against permissive SPDX licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `BSD-2-Clause`, `ISC`) and recording source provenance. Collected **`1,500` merged PRs**.
- **Balanced Dataset Builder (`training/build-training-dataset.js`)**: Produced **`training/reviews_1500.jsonl`** (`479` validated rows across `19` distinct repos: `213` issue rows with `250` findings + `266` clean PRs; `MIT: 341`, `BSD-3-Clause: 97`, `Apache-2.0: 41`). Severity breakdown: `low: 136` (`54.4%`), `medium: 89` (`35.6%`), `high: 25` (`10.0%`).
- **Schema & Leakage Validator (`training/validate-dataset.js`)**: Enforces `{repository, license, diff, findings}`, valid severities, `>= 3` distinct repositories for repository-disjoint splits, deduplicated diffs, and zero exact or 4-gram Jaccard (`>= 0.7`) leakage against evaluation fixtures (`passed: true`, `0` errors).
- **Low-RAM Streaming LoRA Merger (`training/merge-and-build-gguf.py`)**: Because Ollama `0.40.23` removed runtime `ADAPTER` loading (`Error: LoRA adapters are no longer supported`), we wrote a pure-NumPy tensor-by-tensor merger preserving `BF16` via round-to-nearest-even (< 250 MB RAM peak). It merged all **72** target tensors (`q_proj`, `v_proj` × 36 layers, `r=8`, `alpha=16`, `scaling=2.0`) into `Qwen/Qwen2.5-Coder-3B-Instruct` (`overall_max_abs_delta = 0.002768`; `merge_report.json`).
- **GGUF Quantization & Ollama Import (`training/Modelfile.lora`)**: Converted merged shards via `llama.cpp` `b13518` (`5,886.42 MiB` F16) and quantized with `llama-quantize.exe` (`Q4_K_M`, `114.97s`) to **`1,834.82 MiB`** (`4.9876 BPW`, `1,929,911,008` bytes, SHA-256 `ED69015D341CA5DA7A5F25C492EC636A717317E4C57EB8FCDB5CA5ED3002CA89`). Imported as **`cra-qwen3b-lora:latest`** (`c40d8bbf3042`) using the identical template and system layers as stock `qwen2.5-coder:3b` (`f72c60cabf62`).

---

## 8. Experimental Evaluation & Results

All experiments below were actually executed and recorded on `qwen2.5-coder:3b`.

### 8.1 Root-Cause Diagnosis & 4-Fixture Comparison

Diagnostic logging (`cra-batch-CH1gZJ`) revealed that all 4 abstentions in the initial staged pipeline (`cra-batch-9Ufy4O`) were caused by `unmatched_evidence`: `qwen2.5-coder:3b` quoted multi-line blocks containing `BEFORE (base revision)` / `AFTER (proposed revision)` markers while `reviewCode()` previously required an exact single-line match. Secondary diagnostics also exposed Stage 2 echoing clean refactorings and reversing the `discount.py` fix.

| Mode & Run | Bug Detection | False Alarms | Abstentions | Accurate Before/After Explanation | Total Elapsed (s) |
|---|---:|---:|---:|---:|---:|
| Direct baseline (`cra-batch-suYab6`) | 2/2 | 0/2 | 0/4 | 3/4 (`eligible.py` misstated age 18 BEFORE as `False`) | 35.765 |
| Staged initial (`cra-batch-9Ufy4O`) | 0/2 | 0/2 | 4/4 | 0/4 | 13.897 |
| **Staged fixed (`cra-batch-dZU5gI`)** | **2/2** | **0/2** | **0/4** | **4/4** | **24.023** |

### 8.2 Held-Out Ablation Benchmark (8 Unseen Python & JavaScript Diffs)

Evaluated via `node test/evaluate-benchmark.js` (`cra-eval-P9mR5V/summary.json`):

| Metric | Direct (`directReview`) | Staged (`reviewCodeDetailed`) |
|---|---:|---:|
| Total Cases (5 buggy / 3 clean) | 8 | 8 |
| True Positives / False Positives | 5 / 1 (`validate.js`) | 4 / 1 (`validate.js`) |
| False Negatives / True Negatives | 0 / 2 | 1 (`auth.py`) / 2 |
| Abstentions | 0 | 1 (`auth.py` hit `1024`-token cap) |
| Precision / Recall / F1 | 0.833 / 1.000 / 0.909 | 0.800 / 0.800 / 0.800 |
| False-Positive Rate | 0.333 | 0.333 |
| Total / Avg Latency | 35.204s / 4.401s | 68.029s / 8.504s |

**Honest Error Analysis**: Staged review restored the exact `return 0` contract on `average.py` (where Direct changed the contract to `raise ValueError`), cleanly enforced `const` over `var` on `user.js`, and suppressed a hallucinated `convention_violation` on `is_positive.py`. However, the 3B model still miscomputed concrete runtime values on `clamp.js` and `total.js`, misread `validate.js` early-return logic in both modes, and hit the `1024`-token cap on `auth.py` in Staged mode (while Direct recommended the buggy `or` logic on `auth.py`).

### 8.3 Google Colab QLoRA Training Results (Tesla T4 GPU)

| Run | Dataset Split | Base Loss | Val Loss | Test Loss |
|---|---|---:|---:|---:|
| Run 1 (`qwen3b-lora-ac4a6980d25bedc2`) | `18` rows, `6` repos, `3` epochs | `1.5317` | `1.1447` | `1.2006` (**-21.6%**) |
| Run 2 (`qwen3b-lora-4459e61f43fc1bd7`) | `479` rows, `19` repos, `1` epoch (`102` steps) | `1.4782` | `0.2588` | `0.4867` (**-67.1%**) |

### 8.4 Controlled 7-Way A/B Benchmark (`qwen2.5-coder:3b` vs. `cra-qwen3b-lora`)

Evaluated across all 12 cases (4 dev + 8 held-out Python/JS) via `npm run eval:adapter` ([`results/adapter_ab_summary.json`](results/adapter_ab_summary.json)):

| Configuration | TP | FP | FN | TN | Abst | Err | Acc (12) | Prec | Rec | F1 (12) | F1 (HO-8) | Fix Acc (/7) | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`staged_base_base`** *(default)* | 6 | 1 | 1 | 4 | 1 | 1 | **0.833** | 0.857 | 0.857 | 0.857 | 0.800 | **6/7** | 7,957 |
| `direct_base` | 7 | 1 | 0 | 2 | 2 | 2 | 0.750 | **0.875** | **1.000** | **0.933** | **0.909** | 5/7 | 6,399 |
| `direct_ft` | 6 | 1 | 1 | 4 | **0** | **0** | **0.833** | 0.857 | 0.857 | 0.857 | 0.800 | 4/7 | **1,462** |
| `staged_ft_base` *(hybrid)* | 5 | 2 | 2 | 2 | 2 | 2 | 0.583 | 0.714 | 0.714 | 0.714 | 0.600 | 4/7 | 16,262 |
| `staged_ft_ft` | 3 | 1 | 4 | 2 | 3 | 0 | 0.417 | 0.750 | 0.429 | 0.545 | 0.286 | 2/7 | 6,118 |
| `trained_schema_base` | 0 | 0 | 7 | 0 | 12 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0/7 | 1,642 |
| `trained_schema_ft` | 0 | 0 | 7 | 5 | 0 | 0 | 0.417 | 0.000 | 0.000 | 0.000 | 0.000 | 0/7 | 142 |

**Post-Mortem Findings**: Under the exact training prompt, `cra-qwen3b-lora` returned **`{"findings": []}` on 26/26 tested diffs** (`12/12` CRA benchmark + `5/5` test `psf/requests` bugs + `3/3` clean `psf/requests` + `3/3` val `pallets/flask` bugs + `3/3` train `sindresorhus/got` bugs). Clean answers (`16` chars) formed only **`2.6%` of target character mass** (`4,256` chars) yet drove **`55.5%` of gradient updates** (`266/479`) under per-example mean cross-entropy loss, while `pallets/flask` (validation) was **`76.9%` clean (`20/26`)**. Severity skew (`54.4%` `low`) downgraded all accepted `staged_ft_ft` bugs to `low`, schema drift triggered `3` `missing_fields` abstentions, and swapping FT/Base on 4 GB VRAM made `staged_ft_base` `2.04×` slower (`16.26s` vs `7.96s`). While `direct_ft` ran **`4.38×` faster** (`1.46s` vs `6.40s`) with `0` errors, it missed `average.py` (`127 ms`) and suggested keeping `x < max` on `clamp.js`. **`Staged Base+Base` remains production default.**

### 8.5 Automated Verification Suites
- `npm run test:offline` (`baseline-offline.js`, `test-diagnostics.js`, `test-security-api.js`): Pattern extraction (3/3), PR #42 signed webhook simulation, all 7 rejection codes + Git metadata/deleted-file tests, `403` fail-closed auth, replay protection, and per-PR locks (**Passed**).
- `node training/validate-dataset.js training/reviews_1500.jsonl`: `479` rows, `19` repos, `0` errors, `0` near-duplicates (**Passed**).
- Live integration checks: Express (`200`), MongoDB Atlas (`[OK] MongoDB connected` with `5s` offline fallback), Ollama `qwen2.5-coder:3b` and `cra-qwen3b-lora:latest` (**Passed**).

---

## 9. Technology Stack

| Layer | Technology | Role |
|---|---|---|
| Runtime & Backend | Node.js v22, Express.js v4 | HTTP server, webhook endpoint, REST APIs |
| Local AI Inference | Ollama (`qwen2.5-coder:3b`) | Open-weight local code review & optional embeddings |
| Database | MongoDB Atlas, Mongoose v8 | Persistent `Review`, `Pattern`, and `Settings` collections |
| GitHub Integration | `@octokit/rest` v20 + PAT + Webhooks | Diff retrieval, PR commenting, HMAC-SHA256 delivery |
| Fine-Tuning | Python, PyTorch, `transformers`, `peft`, `bitsandbytes`, Colab T4 | 4-bit NF4 QLoRA supervised fine-tuning |
| Frontend | HTML5, CSS3, Vanilla JavaScript | Private authenticated dashboard (`dashboard.html`) |

---

## 10. Limitations & Future Scope

1. **Small-Model Reasoning Ceiling**: `qwen2.5-coder:3b` still makes occasional arithmetic/control-flow tracing mistakes on unseen diffs (`clamp.js`, `total.js`, `validate.js`); benchmarking `7B`+ models (`CRA_MODEL`) is a natural hardware-upgrade path.
2. **QLoRA V2 Empty-Array Mode Collapse**: Although Run 2 (`479` rows, `1,500` PRs) cut test loss by **`-67.1%`**, per-example loss dilution from `16`-char `{"findings": []}` targets (`2.6%` of chars, `55.5%` of updates) collapsed recall to `0/26` under the training prompt. V3 training should align JSON with `presentDiff()` + `before_output`/`after_output`, weight loss per token (or cap clean PRs at 20–30%), balance severities, and select checkpoints by **macro-F1 / non-empty bug recall** rather than unweighted `eval_loss`.
3. **In-Memory Replay/Lock State**: `seenDeliveries` and `inFlightPRs` reset on Node process restart; persisting delivery state in MongoDB or Redis would provide durable multi-instance replay recovery.
4. **AST / Static Analysis Augmentation**: Integrating deterministic AST/linter checks (e.g., ESLint, Ruff/AST parsing) alongside LLM verification can catch syntax and boolean bugs without relying on 3B token generation.

---

## 11. Conclusion

CRA 2.0 demonstrates a complete, privacy-preserving, locally hosted AI Code Review Assistant engineered from webhook security all the way through QLoRA fine-tuning, low-RAM streaming LoRA merging (`training/merge-and-build-gguf.py`), `Q4_K_M` GGUF quantization, and controlled A/B benchmarking in Ollama. Crucially, rigorous downstream evaluation prevented a classic ML deployment mistake: shipping a fine-tuned model solely on a `-67.1%` cross-entropy loss drop would have deployed a collapsed reviewer returning `{"findings": []}` on every PR. By keeping **`Staged Base+Base` (`qwen2.5-coder:3b`)** as the default (`0.833` accuracy, `6/7` correct fixes, `0` harmful fixes posted) and documenting the exact root cause and V3 fix, CRA 2.0 delivers both a working tool and an honest, reproducible research benchmark.

---

## 12. References

1. Hui, B., et al. (2024). *Qwen2.5-Coder Technical Report*. Alibaba Group.
2. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
3. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
4. Ning, X., et al. (2023). *Skeleton-of-Thought: Prompting LLMs for Efficient Parallel Generation*.
5. Wei, J., et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. NeurIPS.
6. GitHub REST API & Webhooks Documentation — *Validating Webhook Deliveries & Pull Request Diffs*.
7. Ollama Documentation — *Local Model Serving & Modelfile Specification*.
8. MongoDB & Mongoose Documentation — *Schema Design and Atlas Cloud Clusters*.
