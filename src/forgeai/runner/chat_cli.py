"""Terminal chat interface for a generated agent definition."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer

from forgeai.runner.agent_runner import AgentRunError, AgentRunner
from forgeai.schemas import OutputContract

app = typer.Typer(add_completion=False, help="Chat with a generated ForgeAI agent.")


@app.command()
def main(
    agent_file: Path = typer.Argument(..., exists=True, readable=True),
    question: Optional[str] = typer.Option(None, "--question", "-q"),
    docs: Optional[Path] = typer.Option(None, "--docs", help="Override the agent document folder."),
    config: Optional[Path] = typer.Option(None, "--config"),
) -> None:
    """Answer one question, or enter an interactive chat if no question is supplied."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        runner = AgentRunner.from_file(
            agent_file, doc_folder=docs, config_path=config
        )
        if question is not None:
            _print_answer(runner.answer(question))
            return
        while True:
            try:
                prompt = input("You: ").strip()
            except EOFError:
                break
            if prompt.lower() in {"exit", "quit"}:
                break
            if prompt:
                _print_answer(runner.answer(prompt))
    except (AgentRunError, OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _print_answer(answer: OutputContract) -> None:
    typer.echo(answer.answer)
    if answer.sources:
        typer.echo("Sources: " + ", ".join(source.chunk_id for source in answer.sources))
    if answer.refused and answer.refusal_reason:
        typer.echo(f"Refusal: {answer.refusal_reason}")


if __name__ == "__main__":
    app()
