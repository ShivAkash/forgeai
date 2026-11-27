---
title: ForgeAI
emoji: "\u2692\ufe0f"
colorFrom: gray
colorTo: indigo
sdk: docker
app_port: 7860
---

# ForgeAI

**ForgeAI** is a document-grounded agent factory. Given a short brief and a folder of source documents (`.pdf`, `.csv`, `.txt`, `.md`), it runs an explicit, resumable 8-stage pipeline to extract typed requirements, verify document groundability, generate a constrained agent (`agent.yaml`), synthesize and validate an evaluation suite (`evalset.json`), evaluate with a layered deterministic + cross-model judge, run a bounded critic-optimizer loop with rollback, and emit an honest scorecard and Markdown/JSON report.

---

## Step-by-Step Local Setup

### Prerequisites
- **Python 3.11+**
- **Node.js 20+** and `npm`
- **Optional (for Live runs):** [Ollama](https://ollama.com/) running locally, or any OpenAI-compatible API endpoint + key. *(Replay mode works completely offline without an LLM.)*

### 1. Clone the repository
```bash
git clone <your-github-repo-url>
cd forgeai
```

### 2. Create a Python virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### 3. Configure environment variables
Copy the example environment file and edit it as needed (`.env` is gitignored):
```bash
cp .env.example .env
```
Key variables in `.env`:
- `LLM_BASE_URL` — OpenAI-compatible endpoint (default: `http://localhost:11434/v1` for local Ollama)
- `LLM_API_KEY` — Provider API key (`ollama` for local Ollama)
- `AGENT_MODEL` / `JUDGE_MODEL` — Two distinct model families/sizes (e.g. `qwen2.5:7b-instruct` and `llama3.1:8b`)
- `REPLAY_ONLY` — Set `true` to run strictly in offline Replay mode, or `false` to allow live runs
- `LIVE_RUNS_PER_IP_PER_DAY` — Daily live-run quota per client IP (default: `3`)

### 4. Install frontend dependencies and build the web UI
```bash
cd web
npm ci
npm run build
cd ..
```

### 5. Start the application

#### Option A: Replay mode (offline, no LLM required)
```bash
REPLAY_ONLY=true make serve
```

#### Option B: Live mode with local Ollama
1. Install [Ollama](https://ollama.com/) and pull two distinct model families:
   ```bash
   ollama pull qwen2.5:7b-instruct
   ollama pull llama3.1:8b
   ```
2. Start the server:
   ```bash
   make serve
   ```

Open **http://localhost:7860** in your browser to use the **Factory Console**, **Requirements & Groundability**, **Scorecard**, **Eval Explorer**, **Chat Runner**, **Demo Library**, and **Judge Defenses**.

### 6. Run with Docker (optional)
```bash
docker build -t forgeai .
docker run -p 7860:7860 -e REPLAY_ONLY=true forgeai
```

---

## CLI Usage

Run the end-to-end factory and inspect artifacts from the command line:

```bash
# Run the full 8-stage pipeline
forgeai run \
  --brief samples/hr_policy/brief.txt \
  --docs samples/hr_policy/docs \
  --out runs/my_hr_run \
  --auto

# Single-turn or interactive grounded chat against a generated agent
forgeai chat runs/hr_policy/agent.yaml -q "How many paid leave days do full-time employees get?"

# Run the layered judge and canary suite standalone
forgeai eval --agent runs/hr_policy/agent.yaml --evalset runs/hr_policy/evalset.json --docs samples/hr_policy/docs --out /tmp/hr_eval

# Re-evaluate a saved evalset after updating documents or regenerating an agent
forgeai regression --baseline-run runs/hr_policy --agent runs/hr_policy/agent.yaml --docs samples/hr_policy/docs --out /tmp/hr_reg

# Compare a factory agent against a human-authored agent YAML on the same evalset
forgeai baseline --factory-agent runs/hr_policy/agent.yaml --human-agent samples/fixture_agent.yaml --evalset runs/hr_policy/evalset.json --docs samples/hr_policy/docs --out /tmp/hr_base

# Inspect a saved run report
forgeai report runs/hr_policy
forgeai report runs/unseen_test --json
```

---

## Testing & Linting

```bash
# Backend unit & API tests (pytest)
make test

# Python linter (ruff)
make lint

# Frontend linter & typecheck
cd web && npm run lint && npm run build
```

---

## Architecture Summary

ForgeAI uses an explicit Python orchestrator (`src/forgeai/pipeline.py`) rather than an opaque agent framework. Every inter-stage handoff is a Pydantic v2 schema serialized to disk (`digest.json`, `requirements.json`, `groundability.json`, `agent.yaml`, `evalset.json`, `prompt_tournament.json`, `iterations/iter_N.json`, `optimization.json`, `judge_report.json`, `scorecard.json`, `report.json`, `report.md`).

```text
Brief + Docs
   │
   ▼
[1. Intake & Digest] ──(max 5 clarifications; --auto / --answers)──▶ requirements.json
   │
   ▼
[2. Groundability Guard] ──(hybrid retrieval + LLM yes/no; moves unsupported to must_refuse; aborts if all unsupported)
   │
   ▼
[3. Generator & Tool Rules] ──(bounded retrieval heuristics + deterministic tool veto rules)──▶ agent.yaml
   │
   ▼
[4. Eval Generator & Validator] ──(answerable, refusal, ambiguous, cross_doc; deterministic fact-in-source & dedup checks)
   │
   ▼
[5. Prompt Tournament] ──(3 style variants scored in forward + reverse order)
   │
   ▼
[6. Layered Judge + Canaries] ──(deterministic fact/citation/refusal first + different-family LLM judge + 7 canary cases)
   │
   ▼
[7. Critic-Optimizer Loop] ──(max 3 iterations; 1 patch strategy per failure category; revert if score does not strictly improve)
   │
   ▼
[8. Report & Web UI] ──(raw counts, patch diffs, remaining failures, judge reliability, SSE live UI + Replay mode)
```

See [DESIGN.md](DESIGN.md) for the rationale behind every safeguard and architectural trade-off.

---

## Demo Scorecards (Committed Runs)

All three committed runs under `runs/` were produced unattended using local Ollama models (`qwen2.5:7b-instruct` agent, `llama3.1:8b` judge) and `config/phase8_demo.yaml` (deterministic hashing embedder). Scores are reported unrounded with raw pass counts.

| Run | Domain | Initial Score | Final Score | Optimizer Iterations | Judge Canaries (LLM / Combined) | Det./LLM Disagreements | Uncached Tokens |
|---|---|---:|---:|---|---|---:|---:|
| `runs/hr_policy` | HR Policy (3 PDFs) | 0.6722 (11/30) | 0.6722 (11/30) | 1 (`prompt_defect`, reverted: 0.6722 -> 0.5778) | 7/7 / 7/7 (1.0000) | 8/21 (38.1%) | 0* |
| `runs/ship_spares` | Ship Spares (500+ row CSV + 2 PDFs) | 0.3889 (4/30) | 0.3889 (4/30) | 1 (`prompt_defect`, reverted: 0.3889 -> 0.3889) | 7/7 / 7/7 (1.0000) | 10/14 (71.4%) | 217,183 |
| `runs/unseen_test` | University Admissions (2 TXT + 1 MD) | 0.4444 (2/30) | 0.5278 (6/30) | 3 (iter 1 kept 0.4556, iter 2 kept 0.5278, iter 3 reverted 0.4667) | 7/7 / 7/7 (1.0000) | 12/21 (57.1%) | 261,416 |

\* `runs/hr_policy` hit the local on-disk LLM cache from the preceding run stage (`uncached_tokens: 0`, optimizer iteration latency `0.079s`).

---

## Honest Limitations

- **Token and latency budgets are checked at request boundaries:** one in-flight model call may exceed `--budget-tokens` or `--budget-seconds` before the client stops subsequent calls. Token-limited runs fail explicitly if the provider omits token usage fields.
- **Small local models struggle with strict JSON & refusal flags:** 7B local models occasionally emit malformed schema payloads or refuse in prose while leaving `refused: false`, and LLM-suggested `prompt_defect` patches can degrade performance (the optimizer detects and reverts these).
- **Resumed runs trust the input fingerprint:** `forgeai run` reuses completed stage checkpoints when the input fingerprint matches; pass `--force` to regenerate from scratch.
- **Replay chat scope:** in Replay mode (or when `REPLAY_ONLY=true`), `/api/chat` only answers exact questions from the saved `evalset.json` so it never fabricates live answers without a model.
- **Hashing embedder in committed demos:** `runs/hr_policy`, `runs/ship_spares`, and `runs/unseen_test` were generated with `config/phase8_demo.yaml` (`embedding_backend: hashing`) for offline reproducibility; production/Docker defaults use `config/default.yaml` (`BAAI/bge-small-en-v1.5`).
