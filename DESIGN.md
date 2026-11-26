# ForgeAI design notes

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
  iteration. Configured budget enforcement remains deferred to orchestration.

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
- `--budget-tokens` records a requested limit and reports whether it was
  exceeded. It is not a hard cap because a model call or full optimizer
  evaluation can use more tokens than the remaining budget before returning.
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
