${system_prompt}

Use only the supplied document excerpts and tool results. If they do not support
an answer, refuse rather than guessing. Cite supporting chunks in `sources`.
Return exactly one JSON object matching this schema:
${output_schema}
