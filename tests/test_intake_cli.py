import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).parents[1]
DOCS = ROOT / "samples" / "fixture_docs"


class IntakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        prompt = request["messages"][0]["content"]
        if prompt.startswith("You are clarifying"):
            content = json.dumps(
                {"questions": [f"Question {index}?" for index in range(10)]}
            )
        elif prompt.startswith("Extract a compact set"):
            content = json.dumps(
                {
                    "scope": "Annual leave policy",
                    "audience": "Employees",
                    "tone": "Clear",
                    "must_answer": ["annual leave days"],
                    "must_refuse": [],
                    "warnings": [],
                }
            )
        elif prompt.startswith("Determine whether"):
            content = json.dumps(
                {"can_answer": True, "rationale": "The excerpt states the allowance."}
            )
        else:
            self.send_error(400, "Unexpected prompt")
            return

        body = json.dumps(
            {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        return


def test_intake_cli_answers_file_and_prompt_modes_save_typed_artifacts(tmp_path):
    brief = tmp_path / "brief.txt"
    brief.write_text("Build an assistant for the annual leave policy.", encoding="utf-8")
    answer_text = "Use the supplied leave policy only."
    answers = tmp_path / "answers.json"
    answers.write_text(
        json.dumps({"answers": {"Question 0?": answer_text}}),
        encoding="utf-8",
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        "retrieval:\n  embedding_backend: hashing\n",
        encoding="utf-8",
    )
    output = tmp_path / "run"
    interactive_output = tmp_path / "interactive-run"

    server = ThreadingHTTPServer(("127.0.0.1", 0), IntakeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    environment = os.environ.copy()
    environment.update(
        {
            "LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "LLM_API_KEY": "test-key",
            "FORGEAI_CACHE_DIR": str(tmp_path / "cache"),
        }
    )
    try:
        command = [
            sys.executable,
            "-m",
            "forgeai.cli",
            "intake",
            "--brief",
            str(brief),
            "--docs",
            str(DOCS),
            "--config",
            str(config),
        ]
        result = subprocess.run(
            [*command, "--out", str(output), "--answers", str(answers)],
            cwd=ROOT,
            env=environment,
            input="",
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        interactive_result = subprocess.run(
            [*command, "--out", str(interactive_output)],
            cwd=ROOT,
            env=environment,
            input="Answer from prompt.\n" * 5,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode == 0, result.stderr
    assert interactive_result.returncode == 0, interactive_result.stderr
    requirements = json.loads((output / "requirements.json").read_text())
    digest = json.loads((output / "digest.json").read_text())
    groundability = json.loads((output / "groundability.json").read_text())
    assert requirements["clarifications"][0] == {
        "q": "Question 0?",
        "a": answer_text,
    }
    assert len(requirements["clarifications"]) == 5
    assert requirements["warnings"]
    assert len(digest["documents"]) == 1
    assert groundability["all_topics_unsupported"] is False
    interactive_requirements = json.loads(
        (interactive_output / "requirements.json").read_text()
    )
    assert len(interactive_requirements["clarifications"]) == 5
    assert all(
        item["a"] == "Answer from prompt."
        for item in interactive_requirements["clarifications"]
    )
