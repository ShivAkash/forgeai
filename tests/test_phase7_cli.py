import json

from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.schemas import OutputContract, OutputSource


def test_root_chat_command_reuses_agent_runner(tmp_path, monkeypatch):
    agent_path = tmp_path / "agent.yaml"
    agent_path.write_text("name: test\n", encoding="utf-8")
    answer = OutputContract(
        answer="20 leave days.",
        sources=[OutputSource(doc="policy.txt", chunk_id="policy.txt#chunk-0")],
    )

    class FixtureRunner:
        def answer(self, question):
            assert question == "How many days?"
            return answer

    monkeypatch.setattr(
        "forgeai.cli.AgentRunner.from_file",
        lambda *_args, **_kwargs: FixtureRunner(),
    )

    result = CliRunner().invoke(
        app,
        ["chat", str(agent_path), "--question", "How many days?"],
    )

    assert result.exit_code == 0, result.output
    assert "20 leave days." in result.output
    assert "policy.txt#chunk-0" in result.output


def test_report_command_displays_saved_markdown_and_json(tmp_path):
    markdown = tmp_path / "report.md"
    structured = tmp_path / "report.json"
    markdown.write_text("# Saved run\n", encoding="utf-8")
    structured.write_text(json.dumps({"final_score": 0.75}), encoding="utf-8")
    runner = CliRunner()

    markdown_result = runner.invoke(app, ["report", str(tmp_path)])
    json_result = runner.invoke(app, ["report", str(tmp_path), "--json"])

    assert markdown_result.exit_code == 0
    assert markdown_result.output == "# Saved run\n"
    assert json_result.exit_code == 0
    assert json_result.output == '{"final_score": 0.75}'
