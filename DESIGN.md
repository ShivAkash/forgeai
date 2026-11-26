# ForgeAI design notes

## Architectural philosophy: explicit pipeline, no framework

- **Why no orchestration framework:** ForgeAI avoids LangChain, LlamaIndex, CrewAI, and AutoGen in favor of a small explicit Python pipeline (`src/forgeai/pipeline.py`). Every stage boundary, retry, JSON repair, tool execution, and rollback is directly inspectable and testable without framework abstractions hiding prompts, silently mutating state, or coupling retrieval to specific vendors.
- **Typed artifacts at every boundary:** All inter-stage data uses strict Pydantic v2 models (`src/forgeai/schemas.py`, `extra="forbid"` via `ForgeModel`) serialized to disk as JSON or YAML (`digest.json`, `requirements.json`, `groundability.json`, `agent.yaml`, `evalset.json`, `prompt_tournament.json`, `optimization.json`, `judge_report.json`, `scorecard.json`, `report.json`, `report.md`). No stage passes free-form dictionaries across checkpoints.
- **Terminal-first core:** The FastAPI backend (`src/forgeai/api/main.py`) and React frontend (`web/`) call the same `run_pipeline` and `AgentRunner` modules used by `forgeai` CLI commands (`src/forgeai/cli.py`).

## Phase 1: Foundation (LLM client, ingestion, tools, runner)

- **Single `LLMClient` (`src/forgeai/llm.py`):** All model traffic routes through one OpenAI-compatible HTTP client using `httpx` and `tenacity` (exponential backoff on transport errors, 429, and 5xx). `repair_json` strips markdown fences, locates the leading JSON container, removes trailing commas, and closes unterminated quotes/brackets without inventing values.
- **Deterministic on-disk LLM cache:** Every chat request hashes `(model, messages, temperature, tools, extra_params)` with SHA-256 and stores the `LLMResponse` atomically via `tempfile.mkstemp` + `os.fsync` + `replace`. Repeated stages or resumed runs reuse exact responses without spending extra tokens.
- **Hybrid retrieval (`src/forgeai/ingest/`):** Documents (`.pdf`, `.csv`, `.txt`, `.md`) are chunked into deterministic word windows with stable `<filename>#chunk-<ordinal>` IDs. `HybridIndex` combines normalized `BM25Okapi` sparse scores with dense cosine similarity (`alpha * sparse + (1 - alpha) * dense`). `BAAI/bge-small-en-v1.5` runs on CPU via `sentence-transformers` by default, with a deterministic SHA-256 hashed-token vector fallback when `embedding_backend: hashing` is configured or `sentence-transformers` is absent. Combining sparse and dense retrieval prevents dense-only misses on exact SKU codes/dollar figures and sparse-only misses on paraphrased questions.
- **Restricted tool execution (`src/forgeai/tools/`):** The built-in `calculator` parses expressions with `ast.parse(..., mode="eval")` and allows only numeric constants and basic arithmetic operators (rejecting calls, imports, attribute access, exponents > 100, and depth > 20; `eval` is never used). `AgentRunner` enforces an allowlist of tools attached to the `AgentDefinition`, caps tool loops at 3 rounds, validates output JSON against the configured Draft 2020-12 JSON Schema, and rejects any cited `chunk_id` not present in the retrieved set.

## Phase 2: Intake and groundability guard

- **Bounded document digest (`src/forgeai/intake/digest.py`):** Builds a fixed-budget `DocDigestBundle` (`max_total_chars=12_000`, up to 3 evenly spaced chunks per document, extracted Markdown/uppercase headings) so small local models (7B–8B) receive representative coverage without exceeding context limits.
- **Capped clarifying interview (`src/forgeai/intake/interviewer.py`):** Prompts the model for clarifying questions, deduplicates them, and enforces a hard cap of 5 (`ClarifyingQuestions.questions` `max_length=5`). Supports interactive Typer prompts, `--answers answers.json`, and `--auto` (conservative heuristic defaults logged as warnings) so evaluation runs are fully unattended.
- **Groundability guard (`src/forgeai/guard/groundability.py`):** For every `must_answer` topic, runs hybrid retrieval, computes deterministic similarity coverage (`hits >= groundability_min_similarity` divided by `min(top_k, len(chunks))`), and asks the LLM whether the retrieved excerpts can answer the topic. Topics with no retrieved evidence above threshold—or negative LLM judgment at sufficient coverage—are marked `unsupported`, moved to `must_refuse`, and surfaced in `warnings`. If all topics are `unsupported`, `ensure_answerable` aborts the pipeline before generation.

## Phase 3: Agent generation and deterministic tool-veto rules

- **Prompt & retrieval synthesis (`src/forgeai/generator/generate.py`):** Computes document statistics (count, word counts, CSV ratio) to select bounded baseline retrieval settings (`chunk_size`, `overlap`, `top_k`, `hybrid_alpha`), allowing the LLM to adjust only within validated bounds (`RetrievalAdjustment`). System prompts are assembled deterministically in code around LLM-generated persona guidance so scope, required/refused topics, unsupported-topic rules, citation requirements, and the JSON output contract cannot be accidentally dropped.
- **Conservative tool-veto rules (`src/forgeai/generator/tool_rules.py`):** Even if the LLM proposes a tool with a plausible justification (`prompts/tool_justification.md`), `enforce_tool_rules` independently vetoes any tool unless deterministic preconditions hold: `csv_lookup` requires a CSV document and lookup/catalogue/price/stock intent in the brief; `calculator` requires numeric-computation intent; `open_meteo` requires weather/forecast/voyage-weather intent; `current_date` requires deadline/date/expiry intent. Every veto is logged. This prevents domain leakage such as attaching `open_meteo` or `csv_lookup` to an HR policy assistant.

## Phase 4: Evaluation generation and deterministic validation

- **Four-way eval synthesis (`src/forgeai/evalgen/generate.py`):** Generates `answerable`, `refusal` (including explicit `must_refuse` adversarial probes), `ambiguous`, and `cross_doc` cases from sampled chunks, committing every generation prompt under `prompts/`. Cross-document synthesis also merges single-doc facts across document pairs when neither half alone spans both documents.
- **Deterministic validator (`src/forgeai/evalgen/validate.py`):** Rejects candidates with missing/unknown chunk IDs, mismatched `expected_sources`, or `expected_facts` that fail `fact_is_supported` against the cited source chunks (after Unicode NFKC normalization, currency/percent/number-word/date canonicalization, and fuzzy window matching with exact numeric-token preservation). Drops near-duplicate questions (`similarity >= 0.92`), enforces target/minimum counts (`target=30`, `minimum=20`) and per-type quotas (`answerable >= 8`, `refusal >= 5`, `ambiguous >= 3`, `cross_doc >= 3`), and logs all drop counts and reasons.

## Phase 5: Layered judge

- Deterministic checks run for every case before any model verdict: normalized
  expected-fact recall, exact expected-versus-cited document matching, and
  agreement between the output contract's `refused` flag and refusal language.
  Refusal cases do not need an LLM call during the main evaluation because these
  checks fully decide the refusal contract.
- The LLM judge uses `judge_model`, which must differ from the effective agent
  model. It runs at temperature zero and returns strict JSON. Its rubric scores
  each expected fact independently as supported or unsupported, checks whether
  the answer addresses the question, and checks grounding against retrieved
  chunks. The response is rejected unless it contains exactly one judgment for
  every expected-fact index. The request uses a dynamically constrained JSON
  schema, including the required fact-index range and exact number of judgments.
- Verbosity is not a scoring dimension. Long answers receive no credit unless
  they state supported expected facts and pass the other checks.
- Evaluation does not rank or compare answers or prompts pairwise: each answer
  is judged against the same case facts and evidence. If a pairwise comparison
  is introduced, it must run in both candidate orders and require agreement;
  otherwise the result is considered position-biased and unusable.
- Final pass is the conjunction of deterministic and LLM passes. A deterministic
  fact, citation, or refusal failure cannot be overridden by an LLM pass.
  Disagreements are logged, and the report includes both a disagreement count
  and rate over cases judged by both layers. The numeric case score averages
  fact recall, citation correctness, and refusal correctness, then is capped by
  the LLM pass bit when a model judgment exists.
- The canary suite includes known-good answers and planted hallucinations,
  contradicted facts, wrong refusals, failed refusals, and verbose answers with
  no expected facts. The final evaluation report records both raw LLM-judge
  canary accuracy and combined-layer canary accuracy; neither is rounded up.

## Phase 6: Critic-optimizer loop

- Failure classification checks retrieved evidence first, then agent errors,
  grounding, refusal correctness, and prompt compliance. The LLM tie-break is
  limited to hallucination versus prompt defect when deterministic evidence and
  the judge result do not decide the category. Every diagnosis records whether
  it was deterministic or LLM-decided.
- Each category has one bounded patch strategy. Retrieval tuning changes one
  configuration grid step at a time; hallucination and refusal patches append
  one targeted rule, with refusal edits constrained to the generated refusal
  section. Prompt-defect suggestions replace only the JSON-encoded persona
  section. All persisted patches are unified diffs.
- The optimizer selects the most frequent failure category, evaluates the
  candidate against the current mean case score, and retains it only on a
  strict score increase. A rejected patch is logged before stopping. The loop
  stops after three iterations, when no failures remain, or when the gain is
  below its configured threshold. Iteration token counts include uncached
  requests through the shared `LLMClient`; latency is measured around each
  iteration.

## Phase 7: Reporting and CLI orchestration

- `forgeai run` checkpoints each typed stage artifact and reuses completed
  outputs when the input fingerprint matches. The fingerprint covers the brief,
  supported top-level document files, effective configuration, intake mode and
  answers, and requested token limit. Changed inputs require `--force` rather
  than silently reusing stale artifacts.
- Iteration score snapshots are grouped by case type and by the failure
  classification at the start of that iteration. The Markdown report includes
  raw pass counts, patch diffs, remaining failure explanations, judge canary
  counts, per-iteration uncached token usage and latency, total uncached token
  usage, and known limitations; the same typed data is written to JSON.
- `--budget-tokens` and `--budget-seconds` enforce run-level limits. The shared
  LLM client refuses new requests when the remaining budget is exhausted and
  the run state persists usage if a limit stops a run. One in-flight response
  may cross a limit before the client can account for its usage; token-limited
  runs fail explicitly if the provider omits token usage. The optimizer retains
  a strictly improving patch, then stops if its gain is below the minimum
  worthwhile threshold.
- `forgeai eval` aliases the existing layered judge command; `forgeai chat`
  uses the same runner library, and `forgeai report` displays the saved report
  without making additional model calls.

## Phase 8: Demo corpora and unseen-input hardening

- The three synthetic corpora are regenerated deterministically by
  `scripts/synthesize_phase8_demos.py`; their source facts and deliberate gaps
  are documented in `prompts/synth_docs_*.md`. The local PDF writer keeps
  regeneration independent of an external PDF-generation package.
- The HR and ship-spares runs use `config/phase8_demo.yaml`, which selects the
  deterministic hashing embedder to avoid model downloads during demo setup.
  Their run artifacts and reports are stored under `runs/hr_policy/` and
  `runs/ship_spares/`; the admissions corpus is kept separately under
  `samples/unseen_test/` to check generalization to a third domain.
- Refusal-question generation sends at most three representative document
  excerpts, capped at 250 words each. The explicit `must_refuse` requirements
  remain complete; bounding only the supporting excerpts keeps this request
  within the context available to small local models.
- PDFs with no extractable text are skipped with a warning when other readable
  documents are available. PDFs with a small but non-empty text layer are kept
  and warned about, so low-text source material remains visible to the user.
- Sparse evidence combined with a negative model judgment is reported as
  partial support, rather than automatically suppressing a topic that has a
  relevant retrieved source. The report warning preserves the disagreement for
  human review; no-evidence and high-coverage negative judgments remain
  unsupported.
- The synthetic corpora intentionally omit selected HR and supplier facts.
  Unsupported topics remain refusal cases; demo scores are recorded as
  evaluated and are not tuned to a target percentage.

## Phase 9: Web application

- The API exposes the existing pipeline and saved artifacts rather than creating
  a separate web-only agent implementation. Pipeline progress is emitted as
  replayable, numbered SSE events so reconnecting clients can resume from their
  last event ID; stage timing, token usage, and cache status come from the
  pipeline itself.
- Live uploads are constrained by extension, per-file and aggregate byte size,
  document count, parsed chunk count, and brief length before starting work.
  Daily quotas are persisted in SQLite per hashed client address and UTC day,
  so the API does not store raw IP addresses or reset the limit on process
  restart. `REPLAY_ONLY` disables live runs without disabling artifact browsing.
- Provider failures switch the run to the committed HR replay and disclose the
  reason. Saved demo chat accepts only exact evaluation questions because
  arbitrary replay answers would be fabricated; live chat still uses the
  generated agent and returns its real retrieval and tool traces.
- The frontend is served from Vite's production build by FastAPI on port 7860.
  Its score, groundability, evaluation, and judge-defense views consume the
  typed run artifacts, keeping the UI consistent with CLI reports and enabling
  every view to function in replay mode without an LLM.

## Phase 10: Human review and comparison workflows

- `forgeai run --human-checkpoint` opens an editable JSON requirements review
  before generation and requires explicit approval. The web upload form offers
  the same pause; its approval endpoint resumes the shared pipeline. Changes to
  must-answer topics are rechecked against the source documents before
  generation.
- The prompt tournament generates three style variants while rebuilding the
  fixed scope, evidence, citation, refusal, and output-contract instructions in
  code. Each candidate is evaluated on the same evalset in forward and reverse
  candidate order. The winner is selected by mean final case score across both
  orders; every evaluation runs the normal judge-defense canaries, which are
  recorded with the comparison in JSON and Markdown.
- `forgeai regression --baseline-run <old-run> --agent <new-agent.yaml>
  --docs <updated-docs> --out <report-dir>` reuses the saved evalset and its
  prior judge report, applies the evalset to the regenerated agent and updated
  documents, and reports pass-to-fail regressions, improvements, score deltas,
  and current judge defenses. The case sets must match exactly.
- `forgeai baseline --factory-agent <agent.yaml> --human-agent <human.yaml>
  --evalset <evalset.json> --docs <docs-dir> --out <report-dir>` evaluates both
  agents on the same cases and reports aggregate scores and per-case winners.
  The human-authored definition is intentionally not generated by ForgeAI:
  Part B requires the human to write it independently for a fair comparison.

## Phase 11: Packaging, hosting, and CI

- **Multi-stage Docker image (`Dockerfile`):** Builds the Vite/React static bundle in `node:20-slim` and copies only `web/dist` into a `python:3.11-slim` runtime image. PyTorch is pulled from the CPU wheel index to avoid downloading multi-gigabyte CUDA libraries inside a CPU runtime.
- **Editable source layout in container:** Core modules resolve `prompts/`, `runs/`, and `web/dist/` relative to the repository root (`Path(__file__).resolve().parents[3]`), so the runtime installs `forgeai` in editable mode (`pip install --no-deps -e .`) with `PYTHONPATH=/app/src` rather than relocating source files into `site-packages`.
- **Zero cold-start embedding download & non-root execution:** `BAAI/bge-small-en-v1.5` is pre-cached into `HF_HOME=/app/.cache/huggingface` during `docker build`, directory ownership is transferred to UID `1000` (`forgeai`, matching Hugging Face Spaces), and `/api/health` is wired into `HEALTHCHECK` on port `7860`.
- **Automated CI & optional warm-up (`.github/workflows/`):** `ci.yml` runs `ruff check src tests`, `pytest -q`, and frontend `npm run lint` + `npm run build` on pushes and pull requests. `warmup.yml` provides an optional scheduled ping against `vars.SPACE_HEALTH_URL` so hosted Spaces stay warm before demos.
