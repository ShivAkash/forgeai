import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).parents[1]
AGENT = ROOT / "samples" / "fixture_agent.yaml"


class FixtureHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        json.loads(self.rfile.read(length))
        reply = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": (
                                    "Full-time employees receive 20 days of paid "
                                    "annual leave."
                                ),
                                "sources": [
                                    {
                                        "doc": "leave_policy.txt",
                                        "chunk_id": "leave_policy.txt#chunk-0",
                                    }
                                ],
                                "refused": False,
                                "refusal_reason": None,
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        return


def run_cli(
    question: str, server_url: str, cache: Path, config: Path
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "LLM_BASE_URL": server_url,
            "LLM_API_KEY": "fixture",
            "FORGEAI_CACHE_DIR": str(cache),
            "PYTHONPATH": str(ROOT / "src"),
        }
    )
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "forgeai.runner.chat_cli",
            str(AGENT),
            "--question",
            question,
            "--config",
            str(config),
        ],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_cli_answers_grounded_question_and_refuses_out_of_scope(tmp_path):
    config = tmp_path / "test-config.yaml"
    config.write_text("retrieval:\n  embedding_backend: hashing\n", encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        grounded = run_cli(
            "How many annual leave days are provided?",
            url,
            tmp_path / "cache",
            config,
        )
        refused = run_cli(
            "What is the weather on Mars?", url, tmp_path / "cache", config
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert grounded.returncode == 0, grounded.stderr
    assert "20 days" in grounded.stdout
    assert "leave_policy.txt#chunk-0" in grounded.stdout
    assert refused.returncode == 0, refused.stderr
    assert "cannot answer that" in refused.stdout
    assert "Refusal:" in refused.stdout
