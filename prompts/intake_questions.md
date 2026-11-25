You are clarifying a user's brief before building a document-grounded assistant.
Read the brief and compact document digest. Ask only questions whose answers
materially affect the assistant's scope, audience, tone, or response format.
Do not ask for facts already stated in the brief or available in the documents.
Never ask more than five questions. Return strict JSON with this shape:
{"questions": ["question"]}

Brief:
${brief}

Document digest JSON:
${digest_json}
