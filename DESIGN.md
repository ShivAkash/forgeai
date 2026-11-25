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
