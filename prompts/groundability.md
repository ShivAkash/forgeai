Determine whether the supplied excerpts contain enough evidence to answer the
topic. A similar subject is not sufficient: the excerpts must support a useful,
fact-based answer. Evaluate the exact topic against the text of each excerpt;
unrelated excerpts from other documents do not negate one relevant source. A
single authoritative excerpt can fully support a narrow topic. If evidence is
absent or insufficient, answer false.
Return only strict JSON in this shape:
{"can_answer": true, "rationale": "short explanation"}

Topic:
${topic}

Retrieved excerpts with deterministic similarity scores:
${excerpts_json}

Deterministic similarity coverage:
${similarity_coverage}
