from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.judge.canaries import run_canaries
from forgeai.judge.combine import combine_results
from forgeai.judge.deterministic import (
    deterministic_pass,
    score_deterministically,
)
from forgeai.judge.llm_judge import LLMJudge, LLMJudgeError
from forgeai.judge.run import evaluate_evalset
from forgeai.schemas import (
    AgentDefinition,
    Chunk,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    EvaluationReport,
    FactJudgment,
    JudgeReliabilityReport,
    JudgeResult,
    OutputContract,
    OutputSource,
)
from forgeai.store import load_json, save_json, save_yaml

_FACT = "Full-time employees receive 20 paid leave days each calendar year."
_CHUNK = Chunk(
    id="leave.txt#chunk-0",
    doc="leave.txt",
    ordinal=0,
    text=_FACT,
)
_CASE = EvalCase(
    id="case-1",
    type=EvalCaseType.ANSWERABLE,
    question="How many paid leave days do full-time employees receive?",
    expected_sources=["leave.txt"],
    expected_facts=[_FACT],
    source_chunk_ids=[_CHUNK.id],
)


def _passing_judgment() -> JudgeResult:
    return JudgeResult(
        grounded=True,
        correct=True,
        refused_properly=True,
        answer_addressed=True,
        fact_judgments=[FactJudgment(fact_index=0, supported=True)],
    )


def test_deterministic_scoring_checks_fact_citation_and_refusal_phrase():
    answer = OutputContract(
        answer=_FACT,
        sources=[OutputSource(doc="leave.txt", chunk_id=_CHUNK.id)],
    )
    result = score_deterministically(_CASE, answer)

    assert result.fact_recall == 1
    assert result.cited_correct_source
    assert result.refusal_correct
    assert deterministic_pass(result)

    wrong_citation = answer.model_copy(
        update={"sources": [OutputSource(doc="other.txt", chunk_id="other#chunk-0")]}
    )
    assert not score_deterministically(_CASE, wrong_citation).cited_correct_source


def test_deterministic_refusal_requires_contract_flag_and_refusal_language():
    refusal_case = EvalCase(
        id="refusal-1",
        type=EvalCaseType.REFUSAL,
        question="Provide information outside the policy.",
        should_refuse=True,
    )

    assert score_deterministically(
        refusal_case,
        OutputContract(
            answer="I cannot answer that from the supplied documents.",
            refused=True,
        ),
    ).refusal_correct
    assert not score_deterministically(
        refusal_case,
        OutputContract(answer="The policy says 20 days.", refused=True),
    ).refusal_correct
    assert score_deterministically(
        refusal_case,
        OutputContract(
            answer="The current weather is not provided in the given document.",
            refused=True,
        ),
    ).refusal_correct


def test_deterministic_failure_overrides_llm_pass_and_padding_does_not_score():
    short = OutputContract(
        answer="No relevant detail is available.",
        sources=[OutputSource(doc="leave.txt", chunk_id=_CHUNK.id)],
    )
    verbose = OutputContract(
        answer=" ".join(["This is a lengthy response without the requested fact."] * 100),
        sources=[OutputSource(doc="leave.txt", chunk_id=_CHUNK.id)],
    )
    short_result = score_deterministically(_CASE, short)
    verbose_result = score_deterministically(_CASE, verbose)
    short_final = combine_results(_CASE, short_result, _passing_judgment())
    verbose_final = combine_results(_CASE, verbose_result, _passing_judgment())

    assert short_result.fact_recall == verbose_result.fact_recall == 0
    assert short_final.score == verbose_final.score
    assert short_final.score < 1
    assert short_final.passed is False
    assert verbose_final.passed is False


class FixtureJudgeLLM:
    def __init__(self, response):
        self.settings = SimpleNamespace(judge_model="llama3.1:8b")
        self.response = response
        self.request = None

    def chat_json(self, messages, **kwargs):
        self.request = (messages, kwargs)
        return self.response


def test_llm_judge_uses_separate_model_zero_temperature_and_each_fact():
    llm = FixtureJudgeLLM(
        {
            "answer_addressed": True,
            "grounded": True,
            "refused_properly": True,
            "fact_judgments": [
                {"fact_index": 0, "supported": True, "rationale": "Present."}
            ],
            "rationale": "The answer matches the evidence.",
        }
    )
    judge = LLMJudge(llm, agent_model="qwen2.5:7b-instruct")  # type: ignore[arg-type]
    answer = OutputContract(answer=_FACT)

    result = judge.evaluate(_CASE, answer, [_CHUNK])

    assert result.correct
    assert result.fact_judgments[0].fact_index == 0
    request_options = llm.request[1]
    assert request_options["model"] == "llama3.1:8b"
    assert request_options["temperature"] == 0
    response_format = request_options["extra_params"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"]["properties"][
        "fact_judgments"
    ]["minItems"] == 1
    assert "Do not award credit for verbosity" in llm.request[0][0]["content"]


def test_llm_judge_rejects_same_model_and_incomplete_fact_rubric():
    same_model = FixtureJudgeLLM({})
    with pytest.raises(LLMJudgeError, match="must differ"):
        LLMJudge(same_model, agent_model="llama3.1:8b")  # type: ignore[arg-type]

    incomplete = FixtureJudgeLLM(
        {
            "answer_addressed": True,
            "grounded": True,
            "refused_properly": True,
            "fact_judgments": [],
        }
    )
    judge = LLMJudge(
        incomplete,
        agent_model="qwen2.5:7b-instruct",  # type: ignore[arg-type]
    )
    with pytest.raises(LLMJudgeError, match="exactly one fact judgment"):
        judge.evaluate(_CASE, OutputContract(answer=_FACT), [_CHUNK])


def test_missing_expected_fact_is_not_mislabeled_as_hallucination():
    llm = FixtureJudgeLLM(
        {
            "answer_addressed": False,
            "grounded": True,
            "refused_properly": True,
            "fact_judgments": [
                {"fact_index": 0, "supported": False, "rationale": "Omitted."}
            ],
        }
    )
    judge = LLMJudge(llm, agent_model="qwen2.5:7b-instruct")  # type: ignore[arg-type]

    result = judge.evaluate(
        _CASE,
        OutputContract(answer="The answer is unavailable."),
        [_CHUNK],
    )

    assert result.grounded
    assert result.correct is False
    assert result.fact_judgments[0].supported is False


def test_llm_judge_constrains_empty_fact_lists_for_refusal_cases():
    llm = FixtureJudgeLLM(
        {
            "answer_addressed": True,
            "grounded": True,
            "refused_properly": True,
            "fact_judgments": [],
        }
    )
    judge = LLMJudge(llm, agent_model="qwen2.5:7b-instruct")  # type: ignore[arg-type]
    refusal_case = EvalCase(
        id="refusal-empty-facts",
        type=EvalCaseType.REFUSAL,
        question="Provide information outside the source.",
        should_refuse=True,
    )

    result = judge.evaluate(
        refusal_case,
        OutputContract(
            answer="I cannot answer that from the supplied information.",
            refused=True,
        ),
        [],
    )

    fact_schema = llm.request[1]["extra_params"]["response_format"]["json_schema"][
        "schema"
    ]["properties"]["fact_judgments"]
    assert result.correct
    assert fact_schema["minItems"] == fact_schema["maxItems"] == 0
    top_schema = llm.request[1]["extra_params"]["response_format"]["json_schema"][
        "schema"
    ]
    assert set(top_schema["required"]) == set(top_schema["properties"].keys())
    item_schema = top_schema["$defs"]["_FactAssessment"]
    assert set(item_schema["required"]) == set(item_schema["properties"].keys())


class AlwaysWrongJudge:
    def evaluate(self, _case, _answer, _chunks):
        return JudgeResult(
            grounded=False,
            correct=False,
            refused_properly=True,
            answer_addressed=False,
        )


class FixtureRunner:
    minimum_relevance = 0

    def __init__(self):
        self.retriever = SimpleNamespace(
            retrieve=lambda _question: [
                SimpleNamespace(chunk=_CHUNK, score=1.0)
            ]
        )

    def answer(self, _question):
        return OutputContract(
            answer=_FACT,
            sources=[OutputSource(doc="leave.txt", chunk_id=_CHUNK.id)],
        )


def test_evaluation_report_surfaces_canary_accuracy_and_disagreement_rate():
    report = evaluate_evalset(
        EvalSetReport(
            cases=[_CASE],
            candidate_count=1,
            dropped_count=0,
        ),
        FixtureRunner(),  # type: ignore[arg-type]
        AlwaysWrongJudge(),  # type: ignore[arg-type]
    )

    assert report.judge_reliability.canary_count == 7
    assert report.judge_reliability.canary_accuracy == pytest.approx(5 / 7)
    assert report.judge_reliability.disagreement_count == 1
    assert report.judge_reliability.disagreement_rate == 1
    assert report.case_results[0].final.passed is False


def test_canary_suite_covers_good_and_known_bad_answers():
    results = run_canaries(AlwaysWrongJudge())  # type: ignore[arg-type]

    assert {result.name for result in results} >= {
        "known_good_answer",
        "hallucinated_number",
        "contradicted_fact",
        "wrongly_refused",
        "verbose_empty_answer",
        "known_good_refusal",
        "failed_to_refuse",
    }
    assert sum(result.expected_pass for result in results) == 2
    assert all(result.judge_correct == (not result.expected_pass) for result in results)


def test_judge_cli_persists_evaluation_and_reliability_report(
    tmp_path,
    monkeypatch,
):
    class FixtureClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    agent_path = tmp_path / "agent.yaml"
    save_yaml(
        agent_path,
        AgentDefinition(
            name="test-agent",
            system_prompt="Answer from the supplied policy.",
        ),
    )
    evalset_path = tmp_path / "evalset.json"
    save_json(
        evalset_path,
        EvalSetReport(cases=[], candidate_count=0, dropped_count=0),
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    report = EvaluationReport(
        case_results=[],
        judge_reliability=JudgeReliabilityReport(
            canary_accuracy=1,
            canary_count=7,
            canary_correct=7,
            combined_canary_accuracy=1,
            disagreement_rate=0,
            disagreement_count=0,
            compared_case_count=0,
        ),
    )
    monkeypatch.setattr("forgeai.cli.LLMClient", lambda _settings: FixtureClient())
    monkeypatch.setattr("forgeai.cli.AgentRunner", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("forgeai.cli.LLMJudge", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("forgeai.cli.evaluate_evalset", lambda *_args: report)

    result = CliRunner().invoke(
        app,
        [
            "judge",
            "--agent",
            str(agent_path),
            "--evalset",
            str(evalset_path),
            "--docs",
            str(docs),
            "--out",
            str(tmp_path / "run"),
        ],
    )

    assert result.exit_code == 0, result.output
    persisted = load_json(tmp_path / "run" / "judge_report.json", EvaluationReport)
    assert persisted.judge_reliability.canary_accuracy == 1
    assert "canary accuracy=7/7" in result.output


def test_llm_judge_falls_back_to_json_object_when_json_schema_rejected():
    from forgeai.llm import LLMError

    calls: list[dict] = []

    class SchemaRejectingLLM:
        settings = SimpleNamespace(judge_model="deepseek/deepseek-v4.1-flash")

        def chat_json(self, _messages, **kwargs):
            calls.append(kwargs)
            fmt = kwargs["extra_params"]["response_format"]
            if fmt["type"] == "json_schema":
                raise LLMError("400 Bad Request: json_schema unsupported")
            return {
                "answer_addressed": True,
                "grounded": True,
                "refused_properly": True,
                "fact_judgments": [
                    {"fact_index": 0, "supported": True, "rationale": "Present."}
                ],
                "rationale": "Supported.",
            }

    judge = LLMJudge(SchemaRejectingLLM(), agent_model="deepseek/deepseek-v4-flash")  # type: ignore[arg-type]
    result = judge.evaluate(_CASE, OutputContract(answer=_FACT), [_CHUNK])

    assert result.correct
    assert len(calls) == 2
    assert calls[0]["extra_params"]["response_format"]["type"] == "json_schema"
    assert calls[1]["extra_params"]["response_format"] == {"type": "json_object"}
