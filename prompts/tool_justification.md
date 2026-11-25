Propose only the built-in tools that are necessary for the user's brief.
Provide one short justification for every proposed tool. The application will
independently veto proposals that do not pass its document and intent rules;
do not try to override those rules.
Return strict JSON with exactly this shape:
{"tools": [{"name": "registered_tool_name", "justification": "one-line reason"}]}

Available tools:
${tools_json}

Brief:
${brief}

Requirements:
${requirements_json}

Document digest:
${digest_json}
