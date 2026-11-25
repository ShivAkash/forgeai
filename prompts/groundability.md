Determine whether the supplied excerpts contain enough evidence to answer the
topic. A similar subject is not sufficient: the excerpts must support a useful,
fact-based answer. If evidence is absent or insufficient, answer false.
Return only strict JSON in this shape:
{"can_answer": true, "rationale": "short explanation"}

Topic:
${topic}

Retrieved excerpts with deterministic similarity scores:
${excerpts_json}

Deterministic similarity coverage:
${similarity_coverage}
