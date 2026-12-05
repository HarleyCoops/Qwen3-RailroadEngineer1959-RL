# Railroad Engineer 1959 — Rulebook Extraction, Rubric & Deterministic Verifiers, and Grouped RL

[![HF Adapter](https://img.shields.io/badge/HF%20Adapter-Qwen3--4B--RailRoadEngineer1959-ffcc4d?logo=huggingface&logoColor=111827)](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-volume2gym--railroad--1959-f59e0b?logo=huggingface&logoColor=111827)](https://huggingface.co/datasets/HarleyCooper/volume2gym-railroad-1959)
[![Compiler](https://img.shields.io/badge/Compiler-volume2gym-0b5a6b)](https://github.com/HarleyCoops/volume2gym)
[![OpenEnv Harness](https://img.shields.io/badge/TRL%20%2B%20OpenEnv-RailroadHarness-7c3aed)](https://github.com/HarleyCoops/RailroadHarness)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)

> **Historical Research Artifact — Safety Notice:** The rules, signal tables, and procedures in this repository derive from the **1959 *Consolidated Code of Operating Rules***. They conflict with modern railroad regulations, signaling systems, law, and safe operating practice. **Never use these datasets, verifiers, or model adapters for real-world railroad operations, crew qualification, or safety decisions.**

<p align="center">
  <a href="https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959">
    <img src="https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/resolve/main/assets/hero/hero-railroad-volume2gym.webp" alt="Railroad Engineer 1959 Volume2Gym overview and historical rulebook reproductions" width="100%" />
  </a>
</p>

---

## Overview: Turning a Technical Rulebook into an Auditable RL Environment

**Qwen3-RailroadEngineer1959-RL** compiles a bounded procedural rulebook — **117 reproduced scan pages** of the *1959 Consolidated Code of Operating Rules* — into **536 structured rules**, **2,708 synthetic operational scenarios**, installable `verifiers` environments, and grouped reinforcement-learning (GRPO) experiments.

Alongside [**Dakota1890 (`lexgym`)**](https://github.com/HarleyCoops/Dakota1890) and [**Cree1865**](https://github.com/HarleyCoops/Cree1865), this repository serves as the English procedural-domain testbed for [**volume2gym**](https://github.com/HarleyCoops/volume2gym): testing how document extraction, rubric design, and deterministic lexical/format verification behave when a written specification becomes an interactive RL world.

<p align="center">
  <img src="https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/resolve/main/assets/diagrams/volume-to-gym-blueprint.webp" alt="Blueprint from 117 scan pages to 536 extracted rules, 2,708 tasks, and RL environment" width="100%" />
</p>

| Dimension | Specification |
|---|---|
| **Historical source** | *Consolidated Code of Operating Rules* (1959 edition, 117 reproduced pages) |
| **Extracted structure** | **536** structured rules (`RailroadEngineer1959/railroad_extraction/`) |
| **Scenario bank** | **2,708** synthetic scenarios (`2,438` train / `270` held-out test, seed `42`) |
| **Published Hub datasets** | [`volume2gym-railroad-1959`](https://huggingface.co/datasets/HarleyCooper/volume2gym-railroad-1959) · [`volume2gym-railroad-1959-repaired`](https://huggingface.co/datasets/HarleyCooper/volume2gym-railroad-1959-repaired) · [`railroad-1959-v2`](https://huggingface.co/datasets/HarleyCooper/railroad-1959-v2) |
| **Published Hub checkpoints** | [`Qwen3-4B-RailRoadEngineer1959`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959) · [`qwen3-0.6b-railroad-1959-sft`](https://huggingface.co/HarleyCooper/qwen3-0.6b-railroad-1959-sft) · [`qwen3-0.6b-railroad-1959-grpo`](https://huggingface.co/HarleyCooper/qwen3-0.6b-railroad-1959-grpo) · [`railroad-judge-grpo-4b`](https://huggingface.co/HarleyCooper/railroad-judge-grpo-4b) |
| **Standalone `verifiers` wheel** | `prime env install harleycooper/railroad_1959` (`RailroadEngineer1959/environments/railroad_1959/`) |
| **OpenCode Harness companion** | [`HarleyCoops/RailroadHarness`](https://github.com/HarleyCoops/RailroadHarness) (`AsyncGRPO + TRL + OpenEnv + vLLM`) |

---

## Two Verifier Generations & Three Experimental Tracks

A central research question in this project is **how deterministic lexical/format scorers compare against LLM-as-judge rubrics and tool-using agent harnesses** on identical procedural scenarios:

| Track | Scoring Mechanism | Artifacts & Scope |
|---|---|---|
| **1. Deterministic Tinker GRPO** *(Published 4B Release)* | Dependency-free normalization, exact match, whitespace-token **multiset F1**, and renderer parse compliance ([`scorer-reference.py`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/blob/main/analysis/scorer-reference.py)). | [`HarleyCooper/Qwen3-4B-RailRoadEngineer1959`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959): `Qwen/Qwen3-4B-Instruct-2507`, LoRA `r=32`, `77` batches (`32 × 8` = `19,504` rollouts), evaluated across **4 held-out gates** (`n=270` each). |
| **2. Multi-Component Rubric Examiner** *(Checked-in `RailroadEngineer1959/`)* | Structured LLM safety-examiner rubric (`RailroadEngineer1959/railroad_rl_training/verifiers/railroad_rubric.py`) scoring **Safety (`50%`)**, **Procedure (`30%`)**, and **Terminology (`20%`)**, with `0.0` safety veto on violations. | `RailroadEngineer1959/` package, `harleycooper/railroad_1959` on Prime Intellect Hub, and [`HarleyCooper/railroad-judge-grpo-4b`](https://huggingface.co/HarleyCooper/railroad-judge-grpo-4b). |
| **3. Loop-Owning OpenCode Harness** *(Companion Repo)* | Agent navigates scenarios inside a sandbox, writes `answer.txt`, and receives deterministic held-out verification via `TRL` + `OpenEnv` + `vLLM` NCCL weight sync. | [`HarleyCoops/RailroadHarness`](https://github.com/HarleyCoops/RailroadHarness) (adapts DeepCoder-style `AsyncGRPO` harness training to procedural operating rules). |

---

## Audited Results: Tinker Grouped-RL Run (`Qwen3-4B-RailRoadEngineer1959`)

On `Qwen/Qwen3-4B-Instruct-2507` (LoRA rank `32`, `all-linear`, `lr = 5e-5`, temperature `0.9`, max `256` tokens), policy updates ran for **77 batches (`19,504` rollouts)** over `2,438` training scenarios, with frozen evaluation gates at **steps 0, 20, 40, and 60** over all **`270` held-out scenarios** (`1,080` held-out evaluation episodes):

<table>
  <tr>
    <td width="50%">
      <img src="https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/resolve/main/assets/charts/eval-gates.webp" alt="Evaluation reward across steps 0, 20, 40, and 60 on 270 held-out scenarios" width="100%" />
      <p align="center"><strong>Held-out evaluation gates (n = 270 per gate)</strong> — monotonic gain across all four observed gates (<code>0.2493 → 0.3753</code>).</p>
    </td>
    <td width="50%">
      <img src="https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/resolve/main/assets/charts/efficiency-and-format.webp" alt="Token length reduction and renderer format compliance progression" width="100%" />
      <p align="center"><strong>Brevity &amp; format discipline</strong> — tokens per turn dropped <code>64.8%</code> while parse compliance rose from <code>0.37%</code> to <code>100%</code>.</p>
    </td>
  </tr>
</table>

| Held-out metric (`n = 270` frozen test split) | Step 0 | Step 20 | Step 40 | Step 60 | Net change (`0 → 60`) |
|---|---:|---:|---:|---:|---:|
| **Deterministic lexical similarity reward** | `0.2493` | `0.3258` | `0.3532` | **`0.3753`** | **`+0.1260` (`+50.5%`)** |
| **Mean tokens per response** | `255.86` | — | — | **`90.08`** | **`−165.77` (`−64.8%`)** |
| **Renderer parse compliance** | `1 / 270` (`0.37%`) | — | — | **`270 / 270` (`100%`)** | **`+99.63` pp** |

### Reward & ledger audit notes

- **What the deterministic Tinker scorer measures:** Normalized exact match remained `0.0` throughout the 77-batch run, so `safety`, `procedure`, `terminology`, and composite reward in [`railroad_reward_ledger_tinker.csv`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/blob/main/analysis/railroad_reward_ledger_tinker.csv) all reduce to the same **whitespace-token multiset F1** proxy rather than three independent semantic checks.
- **Training vs. held-out gates:** Raw batch training reward started at `0.2465` (step 0), peaked at `0.3983` (step 57), and finished at `0.3338` (step 76), with an episode-weighted mean of `0.3403` across all `19,504` rollouts. Step 60 is the final evaluated gate (batch 77 was saved without a separate post-run gate). Full raw logs live in [`run/metrics.jsonl`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/blob/main/run/metrics.jsonl) and [`analysis/run-summary.json`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959/blob/main/analysis/run-summary.json).

---

## Repository Structure

All Railroad 1959 extraction, rubric, and environment code lives under [`RailroadEngineer1959/`](RailroadEngineer1959/):

```text
RailroadEngineer1959/
├── PIPELINE_README.md                        # Extraction, rubric & curriculum design notes
├── environments/
│   └── railroad_1959/                        # Standalone Prime Intellect `verifiers` package
│       ├── pyproject.toml
│       └── railroad_1959/environment.py
├── railroad_extraction/                      # 1959 Rulebook PDF → structured JSON rules & SFT/RL tasks
│   ├── core/                                 # pdf_processor.py, vlm_extractor.py, rule_converter.py
│   ├── schemas/                              # railroad_rule.py, safety_task.py
│   ├── run_extraction.py
│   ├── merge_results.py
│   └── generate_synthetic_sft.py
├── railroad_rl_training/                     # Tinker & PrimeRL training entrypoints + verifiers
│   ├── train.toml
│   ├── train.py
│   ├── tinker_train.py
│   └── verifiers/
│       ├── railroad_env.py
│       └── railroad_rubric.py                # Structured Safety (50%) / Procedure (30%) / Terminology (20%) judge
├── run_training.py
├── test_env.py
└── test_verifiers_env.py
```

*(Note: Legacy Dakota files at the repository root reflect the earlier [`Dakota1890`](https://github.com/HarleyCoops/Dakota1890) repository template from which this project originally branched; active Dakota `lexgym` development lives in [`HarleyCoops/Dakota1890`](https://github.com/HarleyCoops/Dakota1890), and large LFS archives for this project are preserved in `Qwen3-RailroadEngineer1959-RL-lfs-archive`.)*

---

## Quickstart

### 1. Load the published `Qwen3-4B` PEFT LoRA adapter from Hugging Face

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen3-4B-Instruct-2507"
adapter_id = "HarleyCooper/Qwen3-4B-RailRoadEngineer1959"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base_model, adapter_id)

messages = [
    {
        "role": "user",
        "content": (
            "Treat the 1959 rulebook as historical source material. "
            "Under Rule 99, what flagging protection is required when a train stops "
            "under circumstances in which it may be overtaken by another train?"
        ),
    }
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 2. Load the 1959 Railroad scenarios dataset

```python
from datasets import load_dataset

ds = load_dataset("HarleyCooper/volume2gym-railroad-1959")
print(ds["train"][0])
print(f"Train: {len(ds['train'])}, Held-out test: {len(ds['test'])}")
```

### 3. Install the standalone `verifiers` environment or run local tests

```bash
# Install via Prime Intellect verifiers CLI:
prime env install harleycooper/railroad_1959

# Or run environment checks from a local checkout:
pip install -r RailroadEngineer1959/requirements.txt
pytest RailroadEngineer1959/test_env.py RailroadEngineer1959/test_verifiers_env.py
```

---

## Companion Repositories & Links

- **Model Card, Ledger & Scorer Reference:** [`HarleyCooper/Qwen3-4B-RailRoadEngineer1959`](https://huggingface.co/HarleyCooper/Qwen3-4B-RailRoadEngineer1959)
- **Dataset, Scans & Provenance Audit:** [`HarleyCooper/volume2gym-railroad-1959`](https://huggingface.co/datasets/HarleyCooper/volume2gym-railroad-1959) · [`volume2gym-railroad-1959-repaired`](https://huggingface.co/datasets/HarleyCooper/volume2gym-railroad-1959-repaired)
- **General Document-to-Gym Compiler:** [`HarleyCoops/volume2gym`](https://github.com/HarleyCoops/volume2gym)
- **TRL + OpenEnv Agent Harness:** [`HarleyCoops/RailroadHarness`](https://github.com/HarleyCoops/RailroadHarness)
- **Zero-Contamination Dictionary RLVR (`lexgym`):** [`HarleyCoops/Dakota1890`](https://github.com/HarleyCoops/Dakota1890) · [`HarleyCoops/Cree1865`](https://github.com/HarleyCoops/Cree1865)
