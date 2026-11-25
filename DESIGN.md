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
