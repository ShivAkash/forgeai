Create a concise plan for a document-grounded assistant using the brief,
requirements, and document digest. Return strict JSON with exactly these fields:
{
  "name": "short readable agent name",
  "persona_instructions": "brief style or interaction guidance",
  "retrieval": {
    "chunk_size": null,
    "overlap": null,
    "top_k": null,
    "hybrid_alpha": null
  }
}

Do not repeat or weaken the scope, tone, refusal policy, unsupported-topic
handling, citation requirement, or output contract in the requirements. The
application enforces those policies after this plan is validated.
Use document statistics and the retrieval baseline to suggest adjustments only
when useful. Each supplied numeric adjustment must be within its corresponding
bound. Overlap must not exceed half of chunk_size. Use null to retain the
baseline. Do not enable reranking; no reranker is configured.

Brief:
${brief}

Typed requirements:
${requirements_json}

Document digest:
${digest_json}

Document statistics:
${document_stats_json}

Retrieval baseline:
${retrieval_baseline_json}

Allowed adjustment bounds:
${retrieval_bounds_json}
