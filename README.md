---
title: ForgeAI
emoji: "\u2692\ufe0f"
colorFrom: slate
colorTo: indigo
sdk: docker
app_port: 7860
---

# ForgeAI

ForgeAI is a document-grounded agent factory. Given a short brief and a folder of source documents (`.pdf`, `.csv`, `.txt`, `.md`), it runs an explicit, resumable pipeline to interview and extract typed requirements, verify document groundability, generate a constrained agent (`agent.yaml`), synthesize and validate an evaluation suite (`evalset.json`), evaluate with a layered deterministic + cross-model judge, run a bounded critic-optimizer loop with rollback, and emit an honest scorecard and Markdown/JSON report.

## 60-Second Quickstart

Run the web app locally in **Replay mode** (no local LLM required to inspect committed runs):

```bash
git clone <your-repo-url> forgeai && cd forgeai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .
cd web && npm ci && cd ..
make web-build
REPLAY_ONLY=true make serve
```

Open `http://localhost:7860` to inspect the Factory Console, Requirements & Groundability, Scorecard, Eval Explorer, Chat Runner (saved eval questions in Replay mode), Demo Library, and **How the factory distrusts itself**.

Verify tests and lint in the same environment:

```bash
make test
make lint
```

Or build and run with Docker on port `7860`:

```bash
docker build -t forgeai .
docker run -p 7860:7860 -e REPLAY_ONLY=true forgeai
```

## Architecture Summary

ForgeAI uses a small explicit Python orchestrator (`src/forgeai/pipeline.py`) rather than an agent framework. Every inter-stage handoff is a Pydantic v2 schema serialized to disk (`digest.json`, `requirements.json`, `groundability.json`, `agent.yaml`, `evalset.json`, `prompt_tournament.json`, `iterations/iter_N.json`, `optimization.json`, `judge_report.json`, `scorecard.json`, `report.json`, `report.md`).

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

## Demo Scorecards (Real Evaluated Runs)

All three committed runs under `runs/` were produced unattended using local Ollama models (`qwen2.5:7b-instruct` agent, `llama3.1:8b` judge) and `config/phase8_demo.yaml` (deterministic hashing embedder). Scores are reported unrounded with raw pass counts.

| Run | Domain | Initial Score | Final Score | Optimizer Iterations | Judge Canaries (LLM / Combined) | Det./LLM Disagreements | Uncached Tokens |
|---|---|---:|---:|---|---|---:|---:|
| `runs/hr_policy` | HR Policy (3 PDFs) | 0.6722 (11/30) | 0.6722 (11/30) | 1 (`prompt_defect`, reverted: 0.6722 -> 0.5778) | 7/7 / 7/7 (1.0000) | 8/21 (38.1%) | 0* |
| `runs/ship_spares` | Ship Spares (500+ row CSV + 2 PDFs) | 0.3889 (4/30) | 0.3889 (4/30) | 1 (`prompt_defect`, reverted: 0.3889 -> 0.3889) | 7/7 / 7/7 (1.0000) | 10/14 (71.4%) | 217,183 |
| `runs/unseen_test` | University Admissions (2 TXT + 1 MD) | 0.4444 (2/30) | 0.5278 (6/30) | 3 (iter 1 kept 0.4556, iter 2 kept 0.5278, iter 3 reverted 0.4667) | 7/7 / 7/7 (1.0000) | 12/21 (57.1%) | 261,416 |

\* `runs/hr_policy` hit the local on-disk LLM cache from the preceding run stage (`uncached_tokens: 0`, optimizer iteration latency `0.079s`).

- **Why scores are not 100%:** The layered judge refuses to average away deterministic contract failures. In `ship_spares`, the 7B agent failed JSON schema validation on several catalogue/terms prompts (`'answer' is a required property`), and across all three runs the agent frequently wrote polite prose explanations ("The handbook does not specify...") while setting `refused: false`, triggering deterministic `wrong_refusal` failures.
- **Inspect saved reports directly:**

```bash
forgeai report runs/hr_policy
forgeai report runs/ship_spares
forgeai report runs/unseen_test --json
```

## Running Locally with Ollama

1. Install [Ollama](https://ollama.com/) and pull two distinct model families (agent vs. judge):

```bash
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b
```

2. Configure environment variables (see `.env.example`):

```bash
cp .env.example .env
```

3. Run the end-to-end factory from the CLI:

```bash
forgeai run \
  --brief samples/hr_policy/brief.txt \
  --docs samples/hr_policy/docs \
  --out runs/my_hr_run \
  --auto
```

Other CLI commands:

```bash
# Interactive or single-turn grounded chat against a generated agent
forgeai chat runs/hr_policy/agent.yaml -q "How many paid leave days do full-time employees get?"

# Run the layered judge and canary suite standalone
forgeai eval --agent runs/hr_policy/agent.yaml --evalset runs/hr_policy/evalset.json --docs samples/hr_policy/docs --out /tmp/hr_eval

# Re-evaluate a saved evalset after updating documents or regenerating an agent
forgeai regression --baseline-run runs/hr_policy --agent runs/hr_policy/agent.yaml --docs samples/hr_policy/docs --out /tmp/hr_reg

# Compare a factory agent against a human-authored agent YAML on the same evalset
forgeai baseline --factory-agent runs/hr_policy/agent.yaml --human-agent samples/fixture_agent.yaml --evalset runs/hr_policy/evalset.json --docs samples/hr_policy/docs --out /tmp/hr_base

# Launch the web UI + API server on :7860
make serve
```

## Deploying to Hugging Face Spaces (Docker SDK)

1. Create a Hugging Face Space with **Docker SDK** (`sdk: docker`, `app_port: 7860` are already configured in this README's YAML header).
2. Push this repository to the Space remote (`git push space main`).
3. Set Space Variables / Secrets:
   - `LLM_BASE_URL`: OpenAI-compatible base URL (for example Groq, OpenRouter, or HF Inference Providers).
   - `LLM_API_KEY`: provider API key (Space Secret).
   - `AGENT_MODEL` and `JUDGE_MODEL`: choose two different model families/sizes supported by your provider.
   - `LIVE_RUNS_PER_IP_PER_DAY`: default `3` (persisted in SQLite per hashed client IP and UTC day).
   - `REPLAY_ONLY`: set to `true` if you want to host the committed demos without exposing live LLM calls, or `false` to allow rate-limited live runs with automatic fallback to Replay mode on provider errors.
4. The Docker image pre-downloads `BAAI/bge-small-en-v1.5` at build time, builds the React frontend, runs as non-root UID `1000`, exposes port `7860`, and defines a `/api/health` healthcheck.
5. Optional: configure `SPACE_HEALTH_URL` as a GitHub repository variable to enable `.github/workflows/warmup.yml` scheduled warm-up pings.

## Honest Limitations

- **Token and latency budgets are checked at request boundaries:** one in-flight model call may exceed `--budget-tokens` or `--budget-seconds` before the client stops subsequent calls. Token-limited runs fail explicitly if the provider omits token usage fields.
- **Small local models struggle with strict JSON & refusal flags:** 7B local models occasionally emit malformed schema payloads or refuse in prose while leaving `refused: false`, and LLM-suggested `prompt_defect` patches can degrade performance (the optimizer detects and reverts these, as seen in `hr_policy`, `ship_spares`, and `unseen_test` iter 3).
- **Resumed runs trust the input fingerprint:** `forgeai run` reuses completed stage checkpoints when the input fingerprint matches; pass `--force` to regenerate from scratch. Token/latency totals for a stage interrupted mid-flight before checkpointing are not retroactively recovered on resume.
- **Replay chat scope:** in Replay mode (or when `REPLAY_ONLY=true`), `/api/chat` only answers exact questions from the saved `evalset.json` so it never fabricates live answers without a model.
- **Hashing embedder in committed Phase 8 demos:** `runs/hr_policy`, `runs/ship_spares`, and `runs/unseen_test` were generated with `config/phase8_demo.yaml` (`embedding_backend: hashing`) for offline reproducibility; production/Docker defaults use `config/default.yaml` (`BAAI/bge-small-en-v1.5`).
