"""Render typed run reports as Markdown without hiding raw counts."""

from __future__ import annotations

import yaml

from forgeai.schemas import IterationScorecard, RunReport, ScoreGroup


def render_markdown(report: RunReport) -> str:
    lines = [
        "# ForgeAI run report",
        "",
        "## Requirements",
        "",
        f"- **Scope:** {report.requirements.scope}",
        f"- **Audience:** {report.requirements.audience}",
        f"- **Tone:** {report.requirements.tone}",
        "",
        "### Must answer",
        "",
    ]
    lines.extend(f"- {item}" for item in report.requirements.must_answer)
    if not report.requirements.must_answer:
        lines.append("- None specified.")
    lines.extend(["", "### Must refuse", ""])
    lines.extend(f"- {item}" for item in report.requirements.must_refuse)
    if not report.requirements.must_refuse:
        lines.append("- None specified.")
    lines.extend(["", "### Clarifications", ""])
    lines.extend(
        f"- **Q:** {item.q} **A:** {item.a}"
        for item in report.requirements.clarifications
    )
    if not report.requirements.clarifications:
        lines.append("- None recorded.")
    lines.extend(["", "### Groundability", ""])
    if report.groundability.assessments:
        for item in report.groundability.assessments:
            lines.append(f"- **{item.verdict.value}** - {item.topic}: {item.note}")
    else:
        lines.append("- No groundability assessments were recorded.")

    warnings = list(
        dict.fromkeys(
            [*report.requirements.warnings, *report.groundability.warnings]
        )
    )
    lines.extend(["", "### Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- None.")

    definition_yaml = yaml.safe_dump(
        report.definition.model_dump(mode="json"),
        sort_keys=False,
        allow_unicode=True,
    )
    lines.extend(
        [
            "",
            "## Final agent definition",
            "",
            _fenced(definition_yaml, "yaml"),
            "",
            "## Scorecard",
            "",
            f"- Initial mean score: **{report.scorecard.initial_score:.4f}** "
            f"({report.scorecard.initial_passed}/{report.scorecard.case_count} passed)",
            f"- Final mean score: **{report.scorecard.final_score:.4f}** "
            f"({report.scorecard.final_passed}/{report.scorecard.case_count} passed)",
            "",
        ]
    )
    if report.scorecard.iterations:
        lines.extend(
            [
                "| Iteration | Breakdown | Group | Score before | Pass before | "
                "Score after | Pass after | Tokens | Latency (s) | Result |",
                "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for iteration in report.scorecard.iterations:
            lines.append(_iteration_row(iteration))
            before = _group_map(iteration.before_breakdown)
            after = _group_map(iteration.after_breakdown)
            for key in sorted(set(before) | set(after)):
                prior = before.get(key)
                current = after.get(key)
                lines.append(
                    _group_row(iteration.iteration, key, prior, current)
                )
    else:
        lines.append("No optimizer patches were required.")

    lines.extend(["", "## Patch history", ""])
    if report.scorecard.iterations:
        for item in report.scorecard.iterations:
            result = "kept" if item.kept else "reverted"
            lines.extend(
                [
                    f"### Iteration {item.iteration}: {item.patch.type} ({result})",
                    "",
                    f"- **Rationale:** {item.patch.rationale or 'Not recorded.'}",
                    f"- **Failures addressed:** "
                    f"{', '.join(item.failures_addressed) or 'None recorded.'}",
                    f"- **Score:** {item.score_before:.4f} -> {item.score_after:.4f}",
                    "",
                    _fenced(item.patch.diff, "diff"),
                    "",
                ]
            )
    else:
        lines.append("No patches were applied.")

    lines.extend(["## Remaining failures", ""])
    if report.remaining_failures:
        for failure in report.remaining_failures:
            lines.extend(
                [
                    f"### {failure.case_id} ({failure.case_type.value}: "
                    f"{failure.category.value})",
                    "",
                    f"- **Question:** {failure.question}",
                    f"- **Cause:** {failure.cause}",
                    f"- **Evidence from classifier:** {failure.rationale}",
                    f"- **Expected facts:** "
                    f"{'; '.join(failure.expected_facts) or 'None specified.'}",
                    f"- **Retrieved chunks:** "
                    f"{', '.join(failure.retrieved_chunk_ids) or 'None.'}",
                    "- **Agent answer:**",
                    "",
                    _fenced(failure.agent_answer, "text"),
                    "",
                ]
            )
    else:
        lines.append("No evaluation failures remain.")

    reliability = report.judge_reliability
    lines.extend(
        [
            "## Judge reliability",
            "",
            f"- LLM-judge canaries correct: "
            f"**{reliability.canary_correct}/{reliability.canary_count}**",
            f"- Combined-layer canaries correct: "
            f"**{reliability.combined_canary_correct}/"
            f"{reliability.canary_count}**",
            f"- Deterministic/LLM disagreements: "
            f"**{reliability.disagreement_count}/"
            f"{reliability.compared_case_count}**",
            "",
            "## Budget usage",
            "",
            f"- Uncached tokens used: **{report.budget_usage.uncached_tokens}**",
            f"- Token limit: "
            f"**{report.budget_usage.token_limit if report.budget_usage.token_limit is not None else 'not set'}**",
            f"- Limit exceeded: **{'yes' if report.budget_usage.over_limit else 'no'}**",
            f"- Optimizer iteration latency: "
            f"**{report.budget_usage.optimizer_latency_seconds:.3f} seconds**",
            "",
            "## Known limitations",
            "",
        ]
    )
    lines.extend(f"- {limitation}" for limitation in report.known_limitations)
    if not report.known_limitations:
        lines.append("- None recorded.")
    return "\n".join(lines).rstrip() + "\n"


def _iteration_row(item: IterationScorecard) -> str:
    result = "kept" if item.kept else "reverted"
    return (
        f"| {item.iteration} | overall | all cases | {item.score_before:.4f} | "
        f"{item.passed_before}/{item.case_count} | {item.score_after:.4f} | "
        f"{item.passed_after}/{item.case_count} | {item.token_usage} | "
        f"{item.latency_seconds:.3f} | {result} |"
    )


def _group_map(groups: list[ScoreGroup]) -> dict[tuple[str, str], ScoreGroup]:
    return {(group.dimension, group.value): group for group in groups}


def _group_row(
    iteration: int,
    key: tuple[str, str],
    before: ScoreGroup | None,
    after: ScoreGroup | None,
) -> str:
    before_score = f"{before.mean_score:.4f}" if before else "-"
    after_score = f"{after.mean_score:.4f}" if after else "-"
    before_pass = (
        f"{before.passed_count}/{before.case_count}" if before else "-"
    )
    after_pass = f"{after.passed_count}/{after.case_count}" if after else "-"
    dimension, value = key
    label = "case type" if dimension == "case_type" else "failure category"
    return (
        f"| {iteration} | {label} | {_cell(value)} | {before_score} | "
        f"{before_pass} | {after_score} | {after_pass} | - | - | - |"
    )


def _cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def _fenced(text: str, language: str) -> str:
    longest = max((len(run) for run in _backtick_runs(text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text.rstrip()}\n{fence}"


def _backtick_runs(text: str) -> list[str]:
    runs: list[str] = []
    current = 0
    for character in text:
        if character == "`":
            current += 1
        elif current:
            runs.append("`" * current)
            current = 0
    if current:
        runs.append("`" * current)
    return runs
