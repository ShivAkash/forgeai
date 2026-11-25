${system_prompt}

Use only the supplied document excerpts and tool results. If they do not support
an answer, refuse rather than guessing. Cite supporting chunks in `sources`.
Copy each `chunk_id` exactly from the retrieved excerpts. Do not abbreviate IDs.
Allowed chunk IDs for this answer: ${allowed_chunk_ids}
Return exactly one JSON object matching this schema:
${output_schema}
