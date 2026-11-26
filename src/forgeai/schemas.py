"""Typed contracts shared by ForgeAI pipeline stages."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

try:
    from enum import StrEnum
except ImportError:  # Python 3.10 compatibility for Hugging Face Spaces

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)

from pydantic import BaseModel, ConfigDict, Field


class ForgeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Brief(ForgeModel):
    raw_text: str
    doc_folder: Path


class Chunk(ForgeModel):
    id: str
    doc: str
    text: str
    ordinal: int = Field(ge=0)


class DocDigest(ForgeModel):
    filename: str
    type: str
    page_or_row_count: int = Field(ge=0)
    headings: list[str] = Field(default_factory=list)
    sampled_chunks: list[str] = Field(default_factory=list)


class DocDigestBundle(ForgeModel):
    documents: list[DocDigest] = Field(min_length=1)


class GroundabilityVerdict(StrEnum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class EvalCaseType(StrEnum):
    ANSWERABLE = "answerable"
    REFUSAL = "refusal"
    AMBIGUOUS = "ambiguous"
    CROSS_DOC = "cross_doc"


class FailureCategory(StrEnum):
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class Groundability(ForgeModel):
    topic: str
    verdict: GroundabilityVerdict
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    note: str = ""
    top_similarity: float = Field(default=0, ge=0, le=1)
    similarity_coverage: float = Field(default=0, ge=0, le=1)
    llm_supported: bool | None = None


class GroundabilityReport(ForgeModel):
    assessments: list[Groundability]
    unsupported_topics: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    all_topics_unsupported: bool = False


class AnswersFile(ForgeModel):
    answers: dict[str, str] = Field(default_factory=dict)


class Clarification(ForgeModel):
    q: str
    a: str


class Requirements(ForgeModel):
    scope: str
    audience: str
    tone: str
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    clarifications: list[Clarification] = Field(default_factory=list, max_length=5)
    groundability: list[Groundability] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ToolSpec(ForgeModel):
    name: str
    description: str
    when_to_use: str = ""
    when_not_to_use: str = ""
    params_schema: dict[str, Any] = Field(default_factory=dict)


class RetrievalConfig(ForgeModel):
    chunk_size: int = Field(default=500, ge=50, le=4000)
    overlap: int = Field(default=80, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    hybrid_alpha: float = Field(default=0.5, ge=0, le=1)
    rerank: bool = False
    embedding_model: str | None = None


class SelectedTool(ForgeModel):
    name: str
    justification: str = ""


class OutputSource(ForgeModel):
    doc: str
    chunk_id: str


class OutputContract(ForgeModel):
    model_config = ConfigDict(extra="allow")

    answer: str
    sources: list[OutputSource] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None


class AgentDefinition(ForgeModel):
    name: str
    version: str = "1.0"
    system_prompt: str
    doc_folder: Path | None = None
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[SelectedTool] = Field(default_factory=list)
    output_contract: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None


class EvalCase(ForgeModel):
    id: str
    type: EvalCaseType
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    source_chunk_ids: list[str] = Field(default_factory=list)
    generation_prompt_ref: str = ""


class EvalSetReport(ForgeModel):
    cases: list[EvalCase]
    candidate_count: int = Field(ge=0)
    dropped_count: int = Field(ge=0)
    drop_reasons: dict[str, int] = Field(default_factory=dict)
    type_counts: dict[str, int] = Field(default_factory=dict)
    target_case_count: int = Field(default=30, ge=1)
    minimum_case_count: int = Field(default=20, ge=1)


class DeterministicResult(ForgeModel):
    fact_recall: float = Field(ge=0, le=1)
    cited_correct_source: bool
    refusal_correct: bool


class FactJudgment(ForgeModel):
    fact_index: int = Field(ge=0)
    supported: bool
    rationale: str = ""


class JudgeResult(ForgeModel):
    grounded: bool
    correct: bool
    refused_properly: bool
    answer_addressed: bool = True
    fact_judgments: list[FactJudgment] = Field(default_factory=list)
    rationale: str = ""


class FinalResult(ForgeModel):
    passed: bool
    score: float = Field(ge=0, le=1)


class CaseResult(ForgeModel):
    case_id: str
    agent_answer: str
    agent_error: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[Chunk] = Field(default_factory=list)
    deterministic: DeterministicResult
    llm_judge: JudgeResult | None = None
    final: FinalResult
    failure_category: FailureCategory | None = None


class CanaryResult(ForgeModel):
    name: str
    expected_pass: bool
    deterministic_pass: bool
    llm_judge_pass: bool
    final_pass: bool
    judge_correct: bool
    final_correct: bool


class JudgeReliabilityReport(ForgeModel):
    canary_accuracy: float = Field(ge=0, le=1)
    canary_count: int = Field(ge=0)
    canary_correct: int = Field(ge=0)
    combined_canary_accuracy: float = Field(ge=0, le=1)
    combined_canary_correct: int = Field(default=0, ge=0)
    disagreement_rate: float = Field(ge=0, le=1)
    disagreement_count: int = Field(ge=0)
    compared_case_count: int = Field(ge=0)


class EvaluationReport(ForgeModel):
    case_results: list[CaseResult]
    canaries: list[CanaryResult] = Field(default_factory=list)
    judge_reliability: JudgeReliabilityReport


class PatchRecord(ForgeModel):
    type: str
    diff: str
    rationale: str = ""


class FailureDiagnosis(ForgeModel):
    case_id: str
    category: FailureCategory
    rationale: str
    decided_by: Literal["deterministic", "llm_tiebreak"]


class IterationCaseScore(ForgeModel):
    case_id: str
    case_type: EvalCaseType
    failure_category: FailureCategory | None = None
    score: float = Field(ge=0, le=1)
    passed: bool


class IterationLog(ForgeModel):
    iteration: int = Field(ge=0)
    patch: PatchRecord
    dominant_category: FailureCategory | None = None
    classifications: list[FailureDiagnosis] = Field(default_factory=list)
    failures_addressed: list[str] = Field(default_factory=list)
    score_before: float = Field(ge=0, le=1)
    score_after: float = Field(ge=0, le=1)
    kept: bool
    case_scores_before: list[IterationCaseScore] = Field(default_factory=list)
    case_scores_after: list[IterationCaseScore] = Field(default_factory=list)
    token_usage: int = Field(default=0, ge=0)
    latency_seconds: float = Field(default=0, ge=0)


class OptimizationReport(ForgeModel):
    definition: AgentDefinition
    evaluation: EvaluationReport
    iterations: list[IterationLog] = Field(default_factory=list)
    stop_reason: str


class ScoreGroup(ForgeModel):
    dimension: Literal["case_type", "failure_category"]
    value: str
    case_count: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    mean_score: float = Field(ge=0, le=1)


class IterationScorecard(ForgeModel):
    iteration: int = Field(ge=1)
    score_before: float = Field(ge=0, le=1)
    score_after: float = Field(ge=0, le=1)
    case_count: int = Field(ge=0)
    passed_before: int = Field(ge=0)
    passed_after: int = Field(ge=0)
    token_usage: int = Field(default=0, ge=0)
    latency_seconds: float = Field(default=0, ge=0)
    kept: bool
    patch: PatchRecord
    failures_addressed: list[str] = Field(default_factory=list)
    before_breakdown: list[ScoreGroup] = Field(default_factory=list)
    after_breakdown: list[ScoreGroup] = Field(default_factory=list)


class ScorecardReport(ForgeModel):
    initial_score: float = Field(ge=0, le=1)
    final_score: float = Field(ge=0, le=1)
    case_count: int = Field(ge=0)
    initial_passed: int = Field(ge=0)
    final_passed: int = Field(ge=0)
    iterations: list[IterationScorecard] = Field(default_factory=list)


class RemainingFailure(ForgeModel):
    case_id: str
    case_type: EvalCaseType
    category: FailureCategory
    question: str
    cause: str
    rationale: str
    agent_answer: str
    expected_facts: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)


class BudgetUsage(ForgeModel):
    uncached_tokens: int = Field(ge=0)
    token_limit: int | None = Field(default=None, ge=1)
    over_limit: bool
    elapsed_seconds: float = Field(default=0, ge=0)
    latency_limit_seconds: float | None = Field(default=None, gt=0)
    over_latency_limit: bool = False
    optimizer_latency_seconds: float = Field(default=0, ge=0)


class HumanCheckpointReport(ForgeModel):
    original_requirements: Requirements
    edited_fields: list[str] = Field(default_factory=list)
    approved_at: datetime


class PromptTournamentEvaluation(ForgeModel):
    mean_score: float = Field(ge=0, le=1)
    case_count: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    judge_reliability: JudgeReliabilityReport


class PromptTournamentCandidate(ForgeModel):
    candidate_id: str
    system_prompt: str
    first_order: PromptTournamentEvaluation
    reverse_order: PromptTournamentEvaluation
    mean_score: float = Field(ge=0, le=1)


class PromptTournamentReport(ForgeModel):
    candidate_order: list[str] = Field(min_length=3, max_length=3)
    reverse_order: list[str] = Field(min_length=3, max_length=3)
    candidates: list[PromptTournamentCandidate] = Field(min_length=3, max_length=3)
    winner_id: str


class RegressionCaseChange(ForgeModel):
    case_id: str
    baseline_score: float = Field(ge=0, le=1)
    current_score: float = Field(ge=0, le=1)
    score_delta: float = Field(ge=-1, le=1)
    baseline_passed: bool
    current_passed: bool
    regressed: bool
    improved: bool


class RegressionReport(ForgeModel):
    baseline_mean_score: float = Field(ge=0, le=1)
    current_mean_score: float = Field(ge=0, le=1)
    net_score_delta: float = Field(ge=-1, le=1)
    case_count: int = Field(ge=1)
    baseline_passed: int = Field(ge=0)
    current_passed: int = Field(ge=0)
    case_changes: list[RegressionCaseChange]
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    evaluation: EvaluationReport


class BaselineAgentScore(ForgeModel):
    agent_name: str
    mean_score: float = Field(ge=0, le=1)
    passed_count: int = Field(ge=0)
    evaluation: EvaluationReport


class BaselineCaseComparison(ForgeModel):
    case_id: str
    factory_score: float = Field(ge=0, le=1)
    human_score: float = Field(ge=0, le=1)
    factory_passed: bool
    human_passed: bool
    winner: Literal["factory", "human", "tie"]


class BaselineComparisonReport(ForgeModel):
    case_count: int = Field(ge=1)
    factory: BaselineAgentScore
    human: BaselineAgentScore
    factory_case_wins: int = Field(ge=0)
    human_case_wins: int = Field(ge=0)
    tied_cases: int = Field(ge=0)
    case_comparisons: list[BaselineCaseComparison]


class RunReport(ForgeModel):
    requirements: Requirements
    groundability: GroundabilityReport
    definition: AgentDefinition
    scorecard: ScorecardReport
    remaining_failures: list[RemainingFailure] = Field(default_factory=list)
    judge_reliability: JudgeReliabilityReport
    budget_usage: BudgetUsage
    known_limitations: list[str] = Field(default_factory=list)
    human_checkpoint: HumanCheckpointReport | None = None
    prompt_tournament: PromptTournamentReport | None = None


class PipelineManifest(ForgeModel):
    input_fingerprint: str


class PipelineState(ForgeModel):
    uncached_tokens: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0, ge=0)
    completed_stages: list[str] = Field(default_factory=list)
