Extract a compact set of assistant requirements from the brief, document digest,
and answered clarifications. Do not invent facts or claim that the documents
support a topic; a separate deterministic guard will check support. Include
out-of-scope requests and topics that should be refused in `must_refuse`.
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
