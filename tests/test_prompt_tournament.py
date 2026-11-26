from types import SimpleNamespace

from forgeai import prompt_tournament
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    DeterministicResult,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    EvaluationReport,
    FinalResult,
    JudgeReliabilityReport,
    Requirements,
)


def _evaluation(score: float) -> EvaluationReport:
    return EvaluationReport(
        case_results=[
            CaseResult(
                case_id="case-1",
                agent_answer="answer",
                deterministic=DeterministicResult(
                    fact_recall=score,
                    cited_correct_source=True,
                    refusal_correct=True,
                ),
                final=FinalResult(passed=score >= 0.7, score=score),
            )
        ],
        judge_reliability=JudgeReliabilityReport(
            canary_accuracy=1,
            canary_count=2,
            canary_correct=2,
            combined_canary_accuracy=1,
            combined_canary_correct=2,
            disagreement_rate=0,
            disagreement_count=0,
            compared_case_count=1,
        ),
    )


def test_tournament_evaluates_both_orders_and_selects_mean_score(
    monkeypatch, tmp_path
):
    base = AgentDefinition(name="assistant", system_prompt="base", model="agent")
    candidates = [
        base.model_copy(update={"system_prompt": f"candidate-{number}"})
        for number in range(1, 4)
    ]
    monkeypatch.setattr(
        prompt_tournament,
        "generate_prompt_candidates",
        lambda *_args: candidates,
    )
    evaluated: list[str] = []
    scores = {
        "candidate-1": iter([0.8, 0.2]),
        "candidate-2": iter([0.6, 0.8]),
        "candidate-3": iter([0.5, 0.7]),
    }

    def evaluate(_evalset, runner, _judge):
        candidate = runner.definition.system_prompt
        evaluated.append(candidate)
        return _evaluation(next(scores[candidate]))

    monkeypatch.setattr(
        prompt_tournament,
        "AgentRunner",
        lambda definition, *_args, **_kwargs: SimpleNamespace(definition=definition),
    )
    monkeypatch.setattr(prompt_tournament, "LLMJudge", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(prompt_tournament, "evaluate_evalset", evaluate)
    llm = SimpleNamespace(settings=SimpleNamespace(agent_model="agent"))
    evalset = EvalSetReport(
        cases=[
            EvalCase(
                id="case-1",
                type=EvalCaseType.ANSWERABLE,
                question="Question?",
            )
        ],
        candidate_count=1,
        dropped_count=0,
    )

    report, winner = prompt_tournament.run_prompt_tournament(
        base,
        Requirements(scope="Policy", audience="Staff", tone="Clear"),
        evalset,
        tmp_path,
        llm,
    )

    assert evaluated == [
        "candidate-1",
        "candidate-2",
        "candidate-3",
        "candidate-3",
        "candidate-2",
        "candidate-1",
    ]
    assert report.candidate_order == ["prompt_1", "prompt_2", "prompt_3"]
    assert report.reverse_order == ["prompt_3", "prompt_2", "prompt_1"]
    assert report.winner_id == "prompt_2"
    assert report.candidates[1].mean_score == 0.7
    assert report.candidates[1].first_order.judge_reliability.canary_count == 2
    assert winner.system_prompt == "candidate-2"


def test_tournament_samples_at_most_three_cases_for_fast_evaluation(
    monkeypatch, tmp_path
):
    base = AgentDefinition(name="assistant", system_prompt="base", model="agent")
    candidates = [
        base.model_copy(update={"system_prompt": f"candidate-{number}"})
        for number in range(1, 4)
    ]
    monkeypatch.setattr(
        prompt_tournament,
        "generate_prompt_candidates",
        lambda *_args: candidates,
    )
    observed_counts: list[int] = []

    def evaluate(evalset_arg, _runner, judge_arg):
        assert judge_arg is None
        observed_counts.append(len(evalset_arg.cases))
        return _evaluation(0.5)

    monkeypatch.setattr(
        prompt_tournament,
        "AgentRunner",
        lambda definition, *_args, **_kwargs: SimpleNamespace(definition=definition),
    )
    monkeypatch.setattr(prompt_tournament, "evaluate_evalset", evaluate)
    llm = SimpleNamespace(settings=SimpleNamespace(agent_model="agent"))
    evalset = EvalSetReport(
        cases=[
            EvalCase(
                id=f"case-{index}",
                type=EvalCaseType.ANSWERABLE if index < 6 else EvalCaseType.REFUSAL,
                question=f"Question {index}?",
                should_refuse=index >= 6,
            )
            for index in range(10)
        ],
        candidate_count=10,
        dropped_count=0,
    )

    prompt_tournament.run_prompt_tournament(
        base,
        Requirements(scope="Policy", audience="Staff", tone="Clear"),
        evalset,
        tmp_path,
        llm,
    )

    assert observed_counts == [3, 3, 3, 3, 3, 3]
