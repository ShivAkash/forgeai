import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_env_example_documents_all_required_variables():
    env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    required = (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "AGENT_MODEL",
        "JUDGE_MODEL",
        "FORGEAI_CACHE_DIR",
        "LIVE_RUNS_PER_IP_PER_DAY",
        "REPLAY_ONLY",
    )
    for name in required:
        assert f"{name}=" in env_text


def test_readme_has_hf_space_frontmatter_and_real_demo_scores():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n")
    frontmatter_end = readme.find("\n---\n", 4)
    assert frontmatter_end != -1
    frontmatter = yaml.safe_load(readme[4:frontmatter_end])
    assert frontmatter["sdk"] == "docker"
    assert frontmatter["app_port"] == 7860

    for demo_id in ("hr_policy", "ship_spares", "unseen_test"):
        report = json.loads(
            (REPO_ROOT / "runs" / demo_id / "report.json").read_text(encoding="utf-8")
        )
        scorecard = report["scorecard"]
        assert f"{scorecard['final_score']:.4f}" in readme
        assert f"{scorecard['final_passed']}/{scorecard['case_count']}" in readme


def test_dockerfile_meets_phase11_packaging_requirements():
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS frontend-builder" in dockerfile
    assert "AS runtime" in dockerfile
    assert "USER forgeai" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/api/health" in dockerfile
    assert "BAAI/bge-small-en-v1.5" in dockerfile
    assert "--port" in dockerfile and "7860" in dockerfile


def test_github_workflows_are_valid_yaml():
    ci = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    assert "push" in ci[True]
    assert "python" in ci["jobs"]
    assert "frontend" in ci["jobs"]

    warmup = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "warmup.yml").read_text(encoding="utf-8")
    )
    assert "schedule" in warmup[True]
    assert "ping" in warmup["jobs"]
