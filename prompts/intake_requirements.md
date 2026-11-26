Extract a compact set of assistant requirements from the brief, document digest,
and answered clarifications. Do not invent facts or claim that the documents
support a topic; a separate deterministic guard will check support. Include
out-of-scope requests and topics that should be refused in `must_refuse`.

`must_answer` is for concrete factual topics the supplied documents should
answer. Split broad topics into specific evidence-checkable subtopics, and keep
supported subtopics separate from missing details that belong in `must_refuse`.
Do not treat the whole topic as unsupported just because one requested detail
is missing. Instructions about citations, response format, tone, style, or tool
use are behavior requirements, not factual topics; include them in `scope` or
`tone`, never in `must_answer` or `must_refuse`.
Clarification answers that use a conservative default because a preference was
not specified are advisory only; do not turn those defaults into factual
requirements or refusal topics.

Return strict JSON with exactly these fields:
{
  "scope": "string",
  "audience": "string",
  "tone": "string",
  "must_answer": ["string"],
  "must_refuse": ["string"],
  "warnings": ["string"]
}

Brief:
${brief}

Document digest JSON:
${digest_json}

Clarifications and any conservative-default warnings:
${clarifications_json}
