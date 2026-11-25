"""Terminal-first ForgeAI commands."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError

from forgeai.config import load_config
from forgeai.guard.groundability import (
    assess_groundability,
    ensure_answerable,
)
from forgeai.intake.digest import build_doc_digest
from forgeai.intake.interviewer import run_intake
from forgeai.llm import LLMClient
from forgeai.schemas import AnswersFile, Brief
from forgeai.store import save_json

app = typer.Typer(add_completion=False, help="ForgeAI factory commands.")


@app.callback()
def main() -> None:
    """Run ForgeAI factory stages from the terminal."""


@app.command()
def intake(
    brief_file: Path = typer.Option(
        ..., "--brief", exists=True, file_okay=True, dir_okay=False, readable=True
    ),
    docs: Path = typer.Option(
        ..., "--docs", exists=True, file_okay=False, dir_okay=True, readable=True
    ),
    out: Path = typer.Option(..., "--out", file_okay=False),
    answers: Optional[Path] = typer.Option(
        None,
        "--answers",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help='JSON object shaped as {"answers": {"question": "answer"}}.',
    ),
    auto: bool = typer.Option(
        False, "--auto", help="Use conservative default answers without prompting."
    ),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Digest documents, interview on the brief, and guard topic groundability."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if answers is not None and auto:
        typer.echo("Error: use either --answers or --auto, not both.", err=True)
        raise typer.Exit(code=2)

    try:
        brief = Brief(
            raw_text=brief_file.read_text(encoding="utf-8"),
            doc_folder=docs.resolve(),
        )
        settings = load_config(config)
        digest = build_doc_digest(
            brief.doc_folder,
            chunk_size=settings.retrieval.chunk_size,
            overlap=settings.retrieval.overlap,
        )
        answers_file = (
            AnswersFile.model_validate_json(answers.read_text(encoding="utf-8"))
            if answers is not None
            else None
        )
        with LLMClient(settings.llm) as llm:
            requirements = run_intake(
                brief.raw_text,
                digest,
                llm,
                answers_file=answers_file,
                auto=auto,
                answer_prompt=lambda question: typer.prompt(question, default=""),
            )
            requirements, groundability = assess_groundability(
                requirements,
                brief.doc_folder,
                llm,
                config_path=config,
            )

        save_json(out / "digest.json", digest)
        save_json(out / "requirements.json", requirements)
        save_json(out / "groundability.json", groundability)
        typer.echo(f"Intake artifacts saved to {out.resolve()}")
        ensure_answerable(groundability)
        typer.echo(requirements.model_dump_json(indent=2))
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
