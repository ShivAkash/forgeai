from forgeai.report.render import render_markdown
from forgeai.report.scorecard import build_remaining_failures, build_scorecard
from forgeai.schemas import (
    AgentDefinition,
    CaseResult,
    DeterministicResult,
    EvalCase,
    EvalCaseType,
    EvalSetReport,
    EvaluationReport,
    FailureCategory,
    FailureDiagnosis,
    FinalResult,
    IterationCaseScore,
    IterationLog,
    JudgeReliabilityReport,
    OptimizationReport,
    PatchRecord,
    Requirements,
    RunReport,
)


def test_scorecard_aggregates_iteration_scores_by_type_and_failure_category():
    optimization = OptimizationReport(
        definition=AgentDefinition(name="report-test", system_prompt="Grounded."),
        evaluation=EvaluationReport(
            case_results=[
                CaseResult(
                    case_id="answer-1",
                    agent_answer="Supported.",
                    deterministic=DeterministicResult(
                        fact_recall=1,
                        cited_correct_source=True,
                        refusal_correct=True,
                    ),
                    final=FinalResult(passed=True, score=1),
                ),
                CaseResult(
                    case_id="refusal-1",
                    agent_answer="Refused.",
                    deterministic=DeterministicResult(
                        fact_recall=1,
                        cited_correct_source=True,
                        refusal_correct=True,
                    ),
                    final=FinalResult(passed=True, score=0.8),
                ),
            ],
            judge_reliability=JudgeReliabilityReport(
                canary_accuracy=0,
                canary_count=0,
                canary_correct=0,
                combined_canary_accuracy=0,
                disagreement_rate=0,
                disagreement_count=0,
                compared_case_count=0,
            ),
        ),
        iterations=[
            IterationLog(
                iteration=1,
                patch=PatchRecord(
                    type="retrieval_miss",
                    diff="--- before\n+++ after\n",
                    rationale="Increase retrieval breadth.",
                ),
                score_before=0.4,
                score_after=0.9,
                kept=True,
                case_scores_before=[
                    IterationCaseScore(
                        case_id="answer-1",
                        case_type=EvalCaseType.ANSWERABLE,
                        failure_category=FailureCategory.RETRIEVAL_MISS,
                        score=0.2,
                        passed=False,
                    ),
                    IterationCaseScore(
                        case_id="refusal-1",
                        case_type=EvalCaseType.REFUSAL,
                        score=0.6,
                        passed=True,
                    ),
                ],
                case_scores_after=[
                    IterationCaseScore(
                        case_id="answer-1",
                        case_type=EvalCaseType.ANSWERABLE,
                        failure_category=FailureCategory.RETRIEVAL_MISS,
                        score=1,
                        passed=True,
                    ),
                    IterationCaseScore(
                        case_id="refusal-1",
                        case_type=EvalCaseType.REFUSAL,
                        score=0.8,
                        passed=True,
                    ),
                ],
            )
        ],
        stop_reason="no_failures",
    )

    scorecard = build_scorecard(optimization)
    iteration = scorecard.iterations[0]
    before = {
        (group.dimension, group.value): group
        for group in iteration.before_breakdown
    }
    after = {
        (group.dimension, group.value): group
        for group in iteration.after_breakdown
    }

    assert scorecard.initial_score == 0.4
    assert scorecard.final_score == 0.9
    assert scorecard.case_count == 2
    assert scorecard.initial_passed == 1
    assert scorecard.final_passed == 2
    assert iteration.case_count == 2
    assert iteration.passed_before == 1
    assert iteration.passed_after == 2
    assert before[("case_type", "answerable")].mean_score == 0.2
    assert after[("failure_category", "retrieval_miss")].mean_score == 1


def test_markdown_report_preserves_raw_counts_and_limitations():
    report = RunReport(
        requirements=Requirements(
            scope="Policy",
            audience="Employees",
            tone="Clear",
            must_answer=["Supported policy questions"],
            warnings=["One topic was unsupported."],
        ),
        groundability={
            "assessments": [],
            "unsupported_topics": [],
            "warnings": ["Review the unsupported topic."],
        },
        definition=AgentDefinition(
            name="report-test",
            system_prompt="Use retrieved evidence.",
        ),
        scorecard={
            "initial_score": 0.2,
            "final_score": 0.8,
            "case_count": 27,
            "initial_passed": 14,
            "final_passed": 21,
            "iterations": [
                {
                    "iteration": 1,
                    "score_before": 0.2,
                    "score_after": 0.8,
                    "case_count": 27,
                    "passed_before": 14,
                    "passed_after": 21,
                    "kept": True,
                    "patch": {
                        "type": "retrieval_miss",
                        "diff": "--- before\n+++ after\n@@\n-top_k: 5\n+top_k: 6\n",
                        "rationale": "Increase retrieval breadth.",
                    },
                    "failures_addressed": ["case-1"],
                    "before_breakdown": [],
                    "after_breakdown": [],
                }
            ],
        },
        judge_reliability={
            "canary_accuracy": 0.8,
            "canary_count": 5,
            "canary_correct": 4,
            "combined_canary_accuracy": 1,
            "combined_canary_correct": 5,
            "disagreement_rate": 0,
            "disagreement_count": 0,
            "compared_case_count": 3,
        },
        budget_usage={
            "uncached_tokens": 123,
            "token_limit": 1000,
            "over_limit": False,
            "optimizer_latency_seconds": 1.25,
        },
        known_limitations=["Token budgets are reported but not enforced."],
    )

    rendered = render_markdown(report)

    assert "21/27" in rendered
    assert "4/5" in rendered
    assert "0/3" in rendered
    assert "Token budgets are reported but not enforced." in rendered
    assert "One topic was unsupported." in rendered
    assert "Supported policy questions" in rendered
    assert "1.250 seconds" in rendered
    assert "top_k: 5" in rendered


def test_remaining_failure_gets_a_plain_language_cause():
    case = EvalCase(
        id="case-1",
        type=EvalCaseType.ANSWERABLE,
        question="How many leave days?",
        expected_facts=["20 leave days"],
    )
    evaluation = EvaluationReport(
        case_results=[
            CaseResult(
                case_id=case.id,
                agent_answer="There are 30 leave days.",
                deterministic=DeterministicResult(
                    fact_recall=0,
                    cited_correct_source=False,
                    refusal_correct=True,
                ),
                final=FinalResult(passed=False, score=0),
            )
        ],
        judge_reliability=JudgeReliabilityReport(
            canary_accuracy=0,
            canary_count=0,
            canary_correct=0,
            combined_canary_accuracy=0,
            disagreement_rate=0,
            disagreement_count=0,
            compared_case_count=0,
        ),
    )
    failures = build_remaining_failures(
        EvalSetReport(cases=[case], candidate_count=1, dropped_count=0),
        evaluation,
        [
            FailureDiagnosis(
                case_id=case.id,
                category=FailureCategory.HALLUCINATION,
                rationale="The answer contradicts the policy.",
                decided_by="deterministic",
            )
        ],
    )

    assert len(failures) == 1
    assert "retrieved evidence did not support" in failures[0].cause
    assert failures[0].question == case.question
