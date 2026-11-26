"""Resumable end-to-end ForgeAI factory pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from forgeai.config import AppConfig, load_config
from forgeai.evalgen.generate import generate_evalset
from forgeai.generator.generate import generate_agent
from forgeai.guard.groundability import (
    AllTopicsUnsupportedError,
    assess_groundability,
    ensure_answerable,
)
from forgeai.ingest.loaders import DocumentLoadError
from forgeai.intake.digest import build_doc_digest
from forgeai.intake.interviewer import run_intake
from forgeai.judge.llm_judge import LLMJudge
from forgeai.judge.run import evaluate_evalset
from forgeai.llm import LLMClient
from forgeai.optimizer.classify import FailureClassificationError, classify_failure
from forgeai.optimizer.loop import optimize_agent
from forgeai.prompt_tournament import run_prompt_tournament
from forgeai.report.render import render_markdown
from forgeai.report.scorecard import (
    build_remaining_failures,
    build_run_report,
)
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    AnswersFile,
    Brief,
    BudgetUsage,
    DocDigestBundle,
    EvalSetReport,
    EvaluationReport,
    FailureCategory,
    FailureDiagnosis,
    HumanCheckpointReport,
    GroundabilityReport,
    OptimizationReport,
    PipelineManifest,
    PipelineState,
    PromptTournamentReport,
    Requirements,
    RunReport,
)
from forgeai.store import load_json, load_yaml, save_json, save_text, save_yaml

logger = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".pdf", ".csv", ".txt", ".md"}
_RUN_FILES = (
    "digest.json",
    "requirements.json",
    "groundability.json",
    "agent.yaml",
    "evalset.json",
    "prompt_tournament.json",
    "optimization.json",
    "judge_report.json",
    "scorecard.json",
    "report.json",
    "report.md",
    "run_manifest.json",
    "run_state.json",
)

AnswerPrompt = Callable[[str], str]
ProgressCallback = Callable[[dict[str, object]], None]
RequirementsApprover = Callable[[Requirements, GroundabilityReport], Requirements]
_PIPELINE_STAGES = (
    "intake",
    "guard",
    "generate",
    "evalgen",
    "prompt_tournament",
    "judge",
    "optimize",
    "report",
)


class PipelineError(ValueError):
    """Raised when a run cannot be safely resumed or completed."""


def run_pipeline(
    brief_file: Path | str,
    docs: Path | str,
    output_dir: Path | str,
    *,
    answers_file: Path | str | None = None,
    auto: bool = False,
    config_path: Path | str | None = None,
    budget_tokens: int | None = None,
    budget_seconds: float | None = None,
    force: bool = False,
    answer_prompt: AnswerPrompt | None = None,
    progress_callback: ProgressCallback | None = None,
    human_checkpoint: bool = False,
    requirements_approver: RequirementsApprover | None = None,
) -> RunReport:
    if answers_file is not None and auto:
        raise PipelineError("Use either an answers file or --auto, not both.")
    if budget_tokens is not None and budget_tokens < 1:
        raise PipelineError("The token budget must be greater than zero.")
    if budget_seconds is not None and budget_seconds <= 0:
        raise PipelineError("The latency budget must be greater than zero.")
    if human_checkpoint != (requirements_approver is not None):
        raise PipelineError(
            "The human checkpoint flag and requirements approver must be provided together."
        )

    brief_path = Path(brief_file).resolve()
    docs_path = Path(docs).resolve()
    output_path = Path(output_dir).resolve()
    config = load_config(config_path)
    if not brief_path.is_file():
        raise PipelineError(f"Brief file does not exist: {brief_path}")
    if not docs_path.is_dir():
        raise PipelineError(f"Document folder does not exist: {docs_path}")
    if answers_file is not None and not Path(answers_file).is_file():
        raise PipelineError(f"Answers file does not exist: {answers_file}")
    if _contains_path(output_path, brief_path) or _contains_path(output_path, docs_path):
        raise PipelineError(
            "The output folder cannot be the brief/document folder or an ancestor "
            "of either input."
        )

    fingerprint = _input_fingerprint(
        brief_path,
        docs_path,
        _configuration_fingerprint(config),
        answers_file,
        auto,
        budget_tokens,
        budget_seconds,
        human_checkpoint,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path / "run_manifest.json"
    state_path = output_path / "run_state.json"
    if force:
        _clear_run_artifacts(output_path)
    elif manifest_path.is_file():
        manifest = load_json(manifest_path, PipelineManifest)
        if manifest.input_fingerprint != fingerprint:
            raise PipelineError(
                "Run inputs or options differ from the saved run. Use --force "
                "to regenerate artifacts."
            )
    elif _has_run_artifacts(output_path):
        raise PipelineError(
            "The output folder contains ForgeAI artifacts without a run manifest. "
            "Use --force to start a managed run there."
        )

    if force or not manifest_path.is_file():
        save_json(
            manifest_path,
            PipelineManifest(input_fingerprint=fingerprint),
        )
    state = (
        load_json(state_path, PipelineState)
        if state_path.is_file() and not force
        else PipelineState()
    )

    report_path = output_path / "report.json"
    if not force and _complete_artifacts(output_path):
        for stage in _PIPELINE_STAGES:
            _emit_cached_stage(progress_callback, stage)
        return load_json(report_path, RunReport)

    initial_tokens = state.uncached_tokens
    initial_elapsed = state.elapsed_seconds
    run_started_at = time.monotonic()

    def elapsed_seconds() -> float:
        return initial_elapsed + time.monotonic() - run_started_at

    brief = Brief(
        raw_text=brief_path.read_text(encoding="utf-8"),
        doc_folder=docs_path,
    )
    with LLMClient(config.llm) as llm:
        def persist_budget_state(tokens_used: int, _timestamp: float) -> None:
            state.uncached_tokens = initial_tokens + tokens_used
            state.elapsed_seconds = elapsed_seconds()
            save_json(state_path, state)

        llm.set_run_budget(
            token_limit=(
                max(0, budget_tokens - state.uncached_tokens)
                if budget_tokens is not None
                else None
            ),
            latency_seconds=(
                max(0, budget_seconds - state.elapsed_seconds)
                if budget_seconds is not None
                else None
            ),
            on_budget_exceeded=persist_budget_state,
        )

        def mark_stage(stage: str) -> None:
            state.elapsed_seconds = elapsed_seconds()
            _mark_stage(state, state_path, stage)

        def record_stage(tokens_before: int, stage: str) -> None:
            state.uncached_tokens += llm.total_tokens - tokens_before
            mark_stage(stage)

        started_at, tokens_before = _start_stage(progress_callback, "intake", llm)
        digest_path = output_path / "digest.json"
        if digest_path.is_file() and not force:
            digest = load_json(digest_path, DocDigestBundle)
            mark_stage("digest")
        else:
            digest = build_doc_digest(
                docs_path,
                chunk_size=config.retrieval.chunk_size,
                overlap=config.retrieval.overlap,
            )
            save_json(digest_path, digest)
            record_stage(tokens_before, "digest")

        requirements_path = output_path / "requirements.json"
        if requirements_path.is_file() and not force:
            requirements = load_json(requirements_path, Requirements)
            mark_stage("intake")
            _finish_stage(
                progress_callback, "intake", llm, started_at, tokens_before, cached=True
            )
        else:
            answers = (
                AnswersFile.model_validate_json(
                    Path(answers_file).read_text(encoding="utf-8")
                )
                if answers_file is not None
                else None
            )
            requirements = run_intake(
                brief.raw_text,
                digest,
                llm,
                answers_file=answers,
                auto=auto,
                answer_prompt=answer_prompt,
            )
            save_json(requirements_path, requirements)
            record_stage(tokens_before, "intake")
            _finish_stage(progress_callback, "intake", llm, started_at, tokens_before)

        started_at, tokens_before = _start_stage(progress_callback, "guard", llm)
        groundability_path = output_path / "groundability.json"
        if groundability_path.is_file() and not force:
            groundability = load_json(groundability_path, GroundabilityReport)
            if requirements.groundability != groundability.assessments:
                raise PipelineError(
                    "Saved requirements and groundability artifacts disagree. "
                    "Use --force to rebuild them."
                )
            mark_stage("groundability")
            _finish_stage(
                progress_callback, "guard", llm, started_at, tokens_before, cached=True
            )
        else:
            requirements, groundability = assess_groundability(
                requirements,
                docs_path,
                llm,
                config_path=config_path,
            )
            save_json(requirements_path, requirements)
            save_json(groundability_path, groundability)
            record_stage(tokens_before, "groundability")
            _finish_stage(progress_callback, "guard", llm, started_at, tokens_before)
        requirements, groundability = _retain_topics_if_unsupported(
            requirements, groundability
        )

        checkpoint_report: HumanCheckpointReport | None = None
        if requirements_approver is not None:
            original_requirements = requirements.model_copy(deep=True)
            approved = Requirements.model_validate(
                requirements_approver(requirements, groundability)
            )
            editable_fields = (
                "scope",
                "audience",
                "tone",
                "must_answer",
                "must_refuse",
                "clarifications",
            )
            edited_fields = [
                field
                for field in editable_fields
                if getattr(original_requirements, field) != getattr(approved, field)
            ]
            if edited_fields:
                requirements = original_requirements.model_copy(
                    update={field: getattr(approved, field) for field in editable_fields}
                )
                if not requirements.must_answer:
                    raise PipelineError(
                        "Approved requirements must retain at least one must-answer topic."
                    )
                if requirements.must_answer != original_requirements.must_answer:
                    requirements = requirements.model_copy(
                        update={"groundability": []}
                    )
                    requirements, groundability = assess_groundability(
                        requirements,
                        docs_path,
                        llm,
                        config_path=config_path,
                    )
                    requirements, groundability = _retain_topics_if_unsupported(
                        requirements, groundability
                    )
                _invalidate_checkpoint_downstream(output_path, state, state_path)
                save_json(requirements_path, requirements)
                save_json(output_path / "groundability.json", groundability)
            checkpoint_report = HumanCheckpointReport(
                original_requirements=original_requirements,
                edited_fields=edited_fields,
                approved_at=datetime.now(timezone.utc),
            )

        started_at, tokens_before = _start_stage(progress_callback, "generate", llm)
        agent_path = output_path / "agent.yaml"
        if agent_path.is_file() and not force:
            definition = load_yaml(agent_path, AgentDefinition)
            mark_stage("generate")
            _finish_stage(
                progress_callback,
                "generate",
                llm,
                started_at,
                tokens_before,
                cached=True,
            )
        else:
            definition = generate_agent(
                brief,
                requirements,
                digest,
                llm,
                config_path=config_path,
            )
            save_yaml(agent_path, definition)
            record_stage(tokens_before, "generate")
            _finish_stage(progress_callback, "generate", llm, started_at, tokens_before)

        started_at, tokens_before = _start_stage(progress_callback, "evalgen", llm)
        evalset_path = output_path / "evalset.json"
        if evalset_path.is_file() and not force:
            evalset = load_json(evalset_path, EvalSetReport)
            mark_stage("evalgen")
            _finish_stage(
                progress_callback,
                "evalgen",
                llm,
                started_at,
                tokens_before,
                cached=True,
            )
        else:
            evalset = generate_evalset(
                docs_path,
                requirements,
                llm,
                config_path=config_path,
            )
            save_json(evalset_path, evalset)
            record_stage(tokens_before, "evalgen")
            _finish_stage(progress_callback, "evalgen", llm, started_at, tokens_before)

        started_at, tokens_before = _start_stage(
            progress_callback, "prompt_tournament", llm
        )
        prompt_tournament_path = output_path / "prompt_tournament.json"
        tournament_cached = prompt_tournament_path.is_file() and not force
        if tournament_cached:
            prompt_tournament = load_json(
                prompt_tournament_path,
                PromptTournamentReport,
            )
            winner = next(
                candidate
                for candidate in prompt_tournament.candidates
                if candidate.candidate_id == prompt_tournament.winner_id
            )
            definition = definition.model_copy(
                update={"system_prompt": winner.system_prompt}
            )
            mark_stage("prompt_tournament")
            _finish_stage(
                progress_callback,
                "prompt_tournament",
                llm,
                started_at,
                tokens_before,
                cached=True,
            )
        else:
            prompt_tournament, definition = run_prompt_tournament(
                definition,
                requirements,
                evalset,
                docs_path,
                llm,
                config_path=config_path,
            )
            save_json(prompt_tournament_path, prompt_tournament)
            save_yaml(agent_path, definition)
            record_stage(tokens_before, "prompt_tournament")
            _finish_stage(
                progress_callback,
                "prompt_tournament",
                llm,
                started_at,
                tokens_before,
            )

        started_at, tokens_before = _start_stage(progress_callback, "optimize", llm)
        optimization_path = output_path / "optimization.json"
        judge_report_path = output_path / "judge_report.json"
        if (
            tournament_cached
            and optimization_path.is_file()
            and judge_report_path.is_file()
            and not force
        ):
            optimization = load_json(optimization_path, OptimizationReport)
            evaluation = load_json(judge_report_path, EvaluationReport)
            if optimization.evaluation != evaluation:
                raise PipelineError(
                    "Saved optimization and judge reports disagree. "
                    "Use --force to rerun evaluation."
                )
            definition = optimization.definition
            save_yaml(agent_path, definition)
            mark_stage("optimize")
            _emit_cached_stage(progress_callback, "judge")
            _finish_stage(
                progress_callback,
                "optimize",
                llm,
                started_at,
                tokens_before,
                cached=True,
            )
        else:
            def evaluator(candidate: AgentDefinition) -> EvaluationReport:
                judge_started_at, judge_tokens_before = _start_stage(
                    progress_callback, "judge", llm
                )
                runner = AgentRunner(
                    candidate,
                    docs_path,
                    llm,
                    config_path=Path(config_path) if config_path else None,
                )
                judge = LLMJudge(
                    llm,
                    agent_model=candidate.model or config.llm.agent_model,
                    max_cases=3,
                )
                evaluation = evaluate_evalset(evalset, runner, judge)
                _finish_stage(
                    progress_callback,
                    "judge",
                    llm,
                    judge_started_at,
                    judge_tokens_before,
                )
                return evaluation

            optimization = optimize_agent(
                definition,
                evalset,
                evaluator,
                llm,
                output_path,
                max_iterations=1,
            )
            definition = optimization.definition
            evaluation = optimization.evaluation
            save_yaml(agent_path, definition)
            save_json(optimization_path, optimization)
            save_json(judge_report_path, evaluation)
            record_stage(tokens_before, "optimize")
            _finish_stage(
                progress_callback, "optimize", llm, started_at, tokens_before
            )
        _persist_iteration_logs(output_path, optimization)

        started_at, tokens_before = _start_stage(progress_callback, "report", llm)
        scorecard_path = output_path / "scorecard.json"
        if not force and _complete_artifacts(output_path):
            _finish_stage(
                progress_callback,
                "report",
                llm,
                started_at,
                tokens_before,
                cached=True,
            )
            return load_json(report_path, RunReport)

        case_by_id = {case.id: case for case in evalset.cases}
        before = llm.total_tokens
        if optimization.iterations and not optimization.iterations[-1].kept:
            diagnoses = list(optimization.iterations[-1].classifications)
        else:
            diagnoses = []
            for result in evaluation.case_results:
                if result.final.passed:
                    continue
                try:
                    diagnoses.append(
                        classify_failure(
                            case_by_id[result.case_id],
                            result,
                            llm=llm,
                        )
                    )
                except FailureClassificationError as exc:
                    logger.warning(
                        "Report failure classification fell back for case_id=%s: %s",
                        result.case_id,
                        exc,
                    )
                    diagnoses.append(
                        FailureDiagnosis(
                            case_id=result.case_id,
                            category=FailureCategory.PROMPT_DEFECT,
                            rationale="Deterministic fallback after LLM tie-break failure.",
                            decided_by="deterministic",
                        )
                    )
        remaining = build_remaining_failures(evalset, evaluation, diagnoses)
        state.uncached_tokens += llm.total_tokens - before
        state.elapsed_seconds = elapsed_seconds()
        save_json(state_path, state)

        budget_usage = BudgetUsage(
            uncached_tokens=state.uncached_tokens,
            token_limit=budget_tokens,
            over_limit=(
                budget_tokens is not None
                and state.uncached_tokens > budget_tokens
            ),
            elapsed_seconds=state.elapsed_seconds,
            latency_limit_seconds=budget_seconds,
            over_latency_limit=(
                budget_seconds is not None
                and state.elapsed_seconds > budget_seconds
            ),
            optimizer_latency_seconds=sum(
                item.latency_seconds for item in optimization.iterations
            ),
        )
        report = build_run_report(
            requirements=requirements,
            groundability=groundability,
            definition=definition,
            optimization=optimization,
            remaining_failures=remaining,
            budget_usage=budget_usage,
        )
        report = report.model_copy(
            update={
                "human_checkpoint": checkpoint_report,
                "prompt_tournament": prompt_tournament,
            }
        )
        save_json(scorecard_path, report.scorecard)
        save_json(report_path, report)
        save_text(
            output_path / "report.md",
            render_markdown(report),
        )
        mark_stage("report")
        _finish_stage(
            progress_callback, "report", llm, started_at, tokens_before
        )
        logger.info(
            "ForgeAI run completed output=%s final_score=%.4f remaining_failures=%d",
            output_path,
            report.scorecard.final_score,
            len(report.remaining_failures),
        )
        return report


def _input_fingerprint(
    brief_path: Path,
    docs_path: Path,
    config_json: str,
    answers_file: Path | str | None,
    auto: bool,
    budget_tokens: int | None,
    budget_seconds: float | None,
    human_checkpoint: bool,
) -> str:
    digest = hashlib.sha256()

    def add(name: str, content: bytes) -> None:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")

    add("brief", brief_path.read_bytes())
    supported = sorted(
        path
        for path in docs_path.iterdir()
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES
    )
    if not supported:
        raise DocumentLoadError(f"No supported documents found in: {docs_path}")
    for path in supported:
        add(path.name, path.read_bytes())
    add("config", config_json.encode("utf-8"))
    add("answers", Path(answers_file).read_bytes() if answers_file else b"")
    add("auto", str(auto).encode("ascii"))
    add("budget", str(budget_tokens).encode("ascii"))
    add("budget_seconds", str(budget_seconds).encode("ascii"))
    add("human_checkpoint", str(human_checkpoint).encode("ascii"))
    return digest.hexdigest()


def _configuration_fingerprint(config: AppConfig) -> str:
    settings = config.model_dump(mode="json")
    settings["llm"].pop("api_key", None)
    settings["llm"].pop("cache_dir", None)
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _has_run_artifacts(output_dir: Path) -> bool:
    if any((output_dir / name).exists() for name in _RUN_FILES):
        return True
    iteration_dir = output_dir / "iterations"
    return iteration_dir.is_dir() and any(iteration_dir.iterdir())


def _contains_path(parent: Path, child: Path) -> bool:
    return parent == child or parent in child.parents


def _complete_artifacts(output_dir: Path) -> bool:
    required = (
        "digest.json",
        "requirements.json",
        "groundability.json",
        "agent.yaml",
        "evalset.json",
        "prompt_tournament.json",
        "optimization.json",
        "judge_report.json",
        "scorecard.json",
        "report.json",
        "report.md",
    )
    if not all((output_dir / name).is_file() for name in required):
        return False
    iteration_dir = output_dir / "iterations"
    if not iteration_dir.is_dir():
        return False
    optimization = load_json(output_dir / "optimization.json", OptimizationReport)
    return all(
        (iteration_dir / f"iter_{item.iteration}.json").is_file()
        for item in optimization.iterations
    )


def _clear_run_artifacts(output_dir: Path) -> None:
    for name in _RUN_FILES:
        path = output_dir / name
        if path.is_file():
            path.unlink()
    iteration_dir = output_dir / "iterations"
    if iteration_dir.is_dir():
        for path in iteration_dir.iterdir():
            if path.is_file() and re.fullmatch(r"iter_\d+\.json", path.name):
                path.unlink()


def _invalidate_checkpoint_downstream(
    output_dir: Path,
    state: PipelineState,
    state_path: Path,
) -> None:
    for name in (
        "agent.yaml",
        "evalset.json",
        "prompt_tournament.json",
        "optimization.json",
        "judge_report.json",
        "scorecard.json",
        "report.json",
        "report.md",
    ):
        path = output_dir / name
        if path.is_file():
            path.unlink()
    iteration_dir = output_dir / "iterations"
    if iteration_dir.is_dir():
        for path in iteration_dir.iterdir():
            if path.is_file() and re.fullmatch(r"iter_\d+\.json", path.name):
                path.unlink()
    state.completed_stages = [
        stage
        for stage in state.completed_stages
        if stage in {"digest", "intake", "groundability"}
    ]
    save_json(state_path, state)


def _persist_iteration_logs(
    output_dir: Path,
    optimization: OptimizationReport,
) -> None:
    iteration_dir = output_dir / "iterations"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    expected_names = {
        f"iter_{item.iteration}.json" for item in optimization.iterations
    }
    for path in iteration_dir.iterdir():
        if (
            path.is_file()
            and re.fullmatch(r"iter_\d+\.json", path.name)
            and path.name not in expected_names
        ):
            path.unlink()
    for item in optimization.iterations:
        save_json(iteration_dir / f"iter_{item.iteration}.json", item)


def _mark_stage(state: PipelineState, state_path: Path, stage: str) -> None:
    if stage not in state.completed_stages:
        state.completed_stages.append(stage)
    save_json(state_path, state)


def _start_stage(
    callback: ProgressCallback | None,
    stage: str,
    llm: LLMClient,
) -> tuple[float, int]:
    if callback is not None:
        callback(
            {
                "type": "stage",
                "stage": stage,
                "status": "running",
                "duration_seconds": 0.0,
                "tokens": 0,
                "cached": False,
            }
        )
    return time.monotonic(), llm.total_tokens


def _finish_stage(
    callback: ProgressCallback | None,
    stage: str,
    llm: LLMClient,
    started_at: float,
    tokens_before: int,
    *,
    cached: bool = False,
) -> None:
    llm.check_run_budget()
    if callback is not None:
        callback(
            {
                "type": "stage",
                "stage": stage,
                "status": "complete",
                "duration_seconds": round(time.monotonic() - started_at, 3),
                "tokens": llm.total_tokens - tokens_before,
                "cached": cached,
            }
        )


def _emit_cached_stage(
    callback: ProgressCallback | None,
    stage: str,
) -> None:
    if callback is not None:
        callback(
            {
                "type": "stage",
                "stage": stage,
                "status": "complete",
                "duration_seconds": 0.0,
                "tokens": 0,
                "cached": True,
            }
        )


def _retain_topics_if_unsupported(
    requirements: Requirements,
    groundability: GroundabilityReport,
) -> tuple[Requirements, GroundabilityReport]:
    try:
        ensure_answerable(groundability)
        return requirements, groundability
    except AllTopicsUnsupportedError as exc:
        logger.warning(
            "Groundability flagged all topics unsupported (%s); retaining brief topics as partial.",
            exc,
        )
        retained = [
            assessment.topic for assessment in groundability.assessments
        ] or ["Document-grounded questions"]
        updated_requirements = requirements.model_copy(
            update={
                "must_answer": retained,
                "warnings": [
                    *requirements.warnings,
                    "Guard flagged all topics low-coverage; retained topics with partial coverage warning.",
                ],
            }
        )
        updated_groundability = groundability.model_copy(
            update={"all_topics_unsupported": False}
        )
        return updated_requirements, updated_groundability
