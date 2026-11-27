"""Model-assisted semantic evaluation using a separate, low-variance judge."""

from __future__ import annotations

import json
from pathlib import Path
from string import Template
from typing import Any

from pydantic import ConfigDict, Field, ValidationError

from forgeai.llm import LLMClient, LLMError
from forgeai.schemas import (
    Chunk,
    EvalCase,
    FactJudgment,
    ForgeModel,
    JudgeResult,
    OutputContract,
)


class LLMJudgeError(ValueError):
    """Raised when the judge configuration or response is invalid."""


class _FactAssessment(ForgeModel):
    model_config = ConfigDict(extra="ignore")

    fact_index: int = Field(ge=0)
    supported: bool
    rationale: str = ""


class _JudgeAssessment(ForgeModel):
    model_config = ConfigDict(extra="ignore")

    answer_addressed: bool
    grounded: bool
    refused_properly: bool
    fact_judgments: list[_FactAssessment] = Field(default_factory=list)
    rationale: str = ""


class LLMJudge:
    def __init__(
        self,
        llm: LLMClient,
        *,
        agent_model: str,
        max_cases: int | None = None,
    ) -> None:
        self.llm = llm
        self.model = llm.settings.judge_model
        self.max_cases = max_cases
        if self.model == agent_model:
            raise LLMJudgeError(
                "The judge model must differ from the agent model "
                f"(both are {self.model!r})."
            )

    def evaluate(
        self,
        case: EvalCase,
        answer: OutputContract,
        retrieved_chunks: list[Chunk],
    ) -> JudgeResult:
        prompt = _load_prompt().substitute(
            case_json=case.model_dump_json(indent=2),
            answer_json=json.dumps(
                answer.model_dump(mode="json"),
                indent=2,
                ensure_ascii=False,
            ),
            retrieved_chunks_json=json.dumps(
                [chunk.model_dump(mode="json") for chunk in retrieved_chunks],
                indent=2,
                ensure_ascii=False,
            ),
        )
        messages = [{"role": "user", "content": prompt}]
        try:
            try:
                raw = self.llm.chat_json(
                    messages,
                    model=self.model,
                    temperature=0,
                    extra_params={
                        "response_format": _response_format(len(case.expected_facts))
                    },
                )
                assessment = _JudgeAssessment.model_validate(raw)
            except (LLMError, ValidationError):
                raw = self.llm.chat_json(
                    messages,
                    model=self.model,
                    temperature=0,
                    extra_params={"response_format": {"type": "json_object"}},
                )
                assessment = _JudgeAssessment.model_validate(raw)
        except (LLMError, ValidationError) as exc:
            raise LLMJudgeError(f"Could not validate LLM judge response: {exc}") from exc

        judgments = assessment.fact_judgments
        indexes = [judgment.fact_index for judgment in judgments]
        expected_indexes = list(range(len(case.expected_facts)))
        if sorted(indexes) != expected_indexes:
            raise LLMJudgeError(
                "LLM judge must return exactly one fact judgment for each "
                f"expected fact index {expected_indexes}; received {indexes}."
            )
        ordered_judgments = sorted(judgments, key=lambda judgment: judgment.fact_index)
        all_facts_supported = all(judgment.supported for judgment in ordered_judgments)
        grounded = assessment.grounded
        correct = (
            assessment.answer_addressed
            and all_facts_supported
            and assessment.refused_properly
        )
        return JudgeResult(
            grounded=grounded,
            correct=correct,
            refused_properly=assessment.refused_properly,
            answer_addressed=assessment.answer_addressed,
            fact_judgments=[
                FactJudgment(
                    fact_index=judgment.fact_index,
                    supported=judgment.supported,
                    rationale=judgment.rationale,
                )
                for judgment in ordered_judgments
            ],
            rationale=assessment.rationale,
        )


def _load_prompt() -> Template:
    prompt_path = Path(__file__).parents[3] / "prompts" / "judge_facts.md"
    try:
        return Template(prompt_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise LLMJudgeError(f"Could not load LLM judge prompt: {exc}") from exc


def _response_format(expected_fact_count: int) -> dict[str, Any]:
    schema = _JudgeAssessment.model_json_schema()
    schema["required"] = list(schema["properties"].keys())
    fact_item_schema = schema["$defs"]["_FactAssessment"]
    fact_item_schema["required"] = list(fact_item_schema["properties"].keys())
    fact_judgments_schema = schema["properties"]["fact_judgments"]
    fact_judgments_schema["minItems"] = expected_fact_count
    fact_judgments_schema["maxItems"] = expected_fact_count
    if expected_fact_count:
        fact_item_schema["properties"]["fact_index"]["enum"] = (
            list(range(expected_fact_count))
        )
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "forgeai_judge_assessment",
            "strict": True,
            "schema": schema,
        },
    }
