import time

from fastapi.testclient import TestClient

from forgeai.api import main as api
from forgeai.llm import LLMError
from forgeai.schemas import GroundabilityReport, Requirements


def test_demo_api_supports_replay_and_saved_chat():
    with TestClient(api.app) as client:
        favicon = client.get("/favicon.svg")
        assert favicon.status_code == 200
        assert favicon.headers["content-type"] == "image/svg+xml"

        demos = client.get("/api/demos")
        assert demos.status_code == 200
        assert {item["id"] for item in demos.json()} == {
            "hr_policy",
            "ship_spares",
            "unseen_test",
        }

        payload = client.get("/api/demos/hr_policy").json()
        assert payload["mode"] == "replay"
        assert len(payload["evalset"]["cases"]) == 30
        question = payload["evalset"]["cases"][0]["question"]
        replay = client.post(
            "/api/chat",
            json={"run_id": "hr_policy", "question": question},
        )

    assert replay.status_code == 200
    assert replay.json()["mode"] == "replay"
    assert replay.json()["tool_calls_captured"] is False
    assert "answer" in replay.json()["answer"]


def test_provider_failure_falls_back_to_replay_and_streams_events(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(api, "_STATE_DIR", tmp_path / "web-state")
    monkeypatch.setattr(api, "_RUN_LIMIT", 1)
    monkeypatch.setattr(api, "_replay_only", lambda: False)
    monkeypatch.setattr(api, "_RUNS", {})

    def fail_with_timeout(*_args, progress_callback=None, **_kwargs):
        if progress_callback:
            progress_callback(
                {
                    "type": "stage",
                    "stage": "intake",
                    "status": "running",
                    "duration_seconds": 0.0,
                    "tokens": 0,
                    "cached": False,
                }
            )
        raise LLMError("LLM request timed out")

    monkeypatch.setattr(api, "run_pipeline", fail_with_timeout)
    with TestClient(api.app) as client:
        created = client.post(
            "/api/runs",
            data={"brief": "Build a grounded policy assistant."},
            files=[("documents", ("policy.txt", b"Leave policy fact.", "text/plain"))],
        )
        assert created.status_code == 202, created.text
        run_id = created.json()["id"]

        record = api._RUNS[run_id]
        deadline = time.monotonic() + 3
        while not record.done and time.monotonic() < deadline:
            time.sleep(0.02)
        assert record.done

        result = client.get(f"/api/runs/{run_id}")
        events = client.get(f"/api/runs/{run_id}/events")
        resumed_events = client.get(
            f"/api/runs/{run_id}/events",
            headers={"Last-Event-ID": "2"},
        )

    assert result.status_code == 200
    assert result.json()["mode"] == "replay"
    assert result.json()["fallback_reason"] == "LLM request timed out"
    assert '"type": "fallback"' in events.text
    assert '"type": "complete"' in events.text
    assert "id: 1\n" not in resumed_events.text
    assert "id: 3\n" in resumed_events.text


def test_replay_only_blocks_live_uploads(monkeypatch):
    monkeypatch.setenv("REPLAY_ONLY", "true")
    with TestClient(api.app) as client:
        response = client.post(
            "/api/runs",
            data={"brief": "Build a grounded policy assistant."},
            files=[("documents", ("policy.txt", b"Leave policy fact.", "text/plain"))],
        )
    assert response.status_code == 503


def test_upload_enforces_file_type_size_and_document_count():
    with TestClient(api.app) as client:
        unsupported = client.post(
            "/api/runs",
            data={"brief": "Build a grounded policy assistant."},
            files=[("documents", ("policy.exe", b"no", "application/octet-stream"))],
        )
        oversized = client.post(
            "/api/runs",
            data={"brief": "Build a grounded policy assistant."},
            files=[
                (
                    "documents",
                    ("large.txt", b"x" * (api._MAX_FILE_BYTES + 1), "text/plain"),
                )
            ],
        )
        too_many = client.post(
            "/api/runs",
            data={"brief": "Build a grounded policy assistant."},
            files=[
                ("documents", (f"policy-{index}.txt", b"x", "text/plain"))
                for index in range(api._MAX_DOCS + 1)
            ],
        )

    assert unsupported.status_code == 415
    assert oversized.status_code == 413
    assert too_many.status_code == 413


def test_web_human_checkpoint_pauses_until_requirements_are_approved(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(api, "_STATE_DIR", tmp_path / "web-state")
    monkeypatch.setattr(api, "_RUN_LIMIT", 1)
    monkeypatch.setattr(api, "_replay_only", lambda: False)
    monkeypatch.setattr(api, "_RUNS", {})
    approvals: list[Requirements] = []

    def wait_for_approval(*_args, requirements_approver, **_kwargs):
        requirements = Requirements(
            scope="Policy",
            audience="Employees",
            tone="Clear",
            must_answer=["Leave allowance"],
        )
        approved = requirements_approver(
            requirements,
            GroundabilityReport(assessments=[]),
        )
        approvals.append(approved)
        raise RuntimeError("Checkpoint test finished.")

    monkeypatch.setattr(api, "run_pipeline", wait_for_approval)
    with TestClient(api.app) as client:
        created = client.post(
            "/api/runs",
            data={
                "brief": "Build a grounded policy assistant.",
                "human_checkpoint": "true",
                "budget_tokens": "250",
                "budget_seconds": "30.5",
            },
            files=[("documents", ("policy.txt", b"Leave policy fact.", "text/plain"))],
        )
        assert created.status_code == 202
        run_id = created.json()["id"]
        record = api._RUNS[run_id]
        assert record.budget_tokens == 250
        assert record.budget_seconds == 30.5

        deadline = time.monotonic() + 3
        while record.pending_requirements is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert record.pending_requirements is not None
        candidate = Requirements.model_validate(
            record.pending_requirements["requirements"]
        ).model_copy(update={"tone": "Formal"})

        approval = client.post(
            f"/api/runs/{run_id}/checkpoint",
            json={"approved": True, "requirements": candidate.model_dump(mode="json")},
        )
        deadline = time.monotonic() + 3
        while not record.done and time.monotonic() < deadline:
            time.sleep(0.02)
        events = client.get(f"/api/runs/{run_id}/events")

    assert approval.status_code == 200
    assert approvals[0].tone == "Formal"
    assert record.error == "Checkpoint test finished."
    assert '"type": "requirements_checkpoint"' in events.text
    assert '"type": "checkpoint_decision"' in events.text


def test_daily_quota_is_persisted_and_limited(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(api, "_RUN_LIMIT", 1)

    assert api._consume_quota("hashed-client") == 0
    assert api._quota_used("hashed-client") == 1
    assert api._consume_quota("hashed-client") is None


def test_forwarded_client_ip_preserves_run_ownership_and_head_health(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(api, "_STATE_DIR", tmp_path / "web-state")
    monkeypatch.setattr(api, "_RUN_LIMIT", 2)
    monkeypatch.setattr(api, "_replay_only", lambda: False)
    monkeypatch.setattr(api, "_RUNS", {})
    monkeypatch.setattr(api, "run_pipeline", lambda *_a, **_kw: (_ for _ in ()).throw(LLMError("timeout")))

    with TestClient(api.app) as client:
        assert client.head("/api/health").status_code == 200
        created = client.post(
            "/api/runs",
            headers={"X-Forwarded-For": "203.0.113.10, 10.16.26.165"},
            data={"brief": "Build a grounded policy assistant."},
            files=[("documents", ("policy.txt", b"Leave policy fact.", "text/plain"))],
        )
        assert created.status_code == 202
        run_id = created.json()["id"]
        record = api._RUNS[run_id]
        deadline = time.monotonic() + 3
        while not record.done and time.monotonic() < deadline:
            time.sleep(0.02)

        events = client.get(
            f"/api/runs/{run_id}/events",
            headers={"X-Forwarded-For": "203.0.113.10, 10.16.21.241"},
        )
        other_client = client.get(
            f"/api/runs/{run_id}/events",
            headers={"X-Forwarded-For": "198.51.100.77, 10.16.21.241"},
        )

    assert events.status_code == 200
    assert '"type": "fallback"' in events.text
    assert other_client.status_code == 404


def test_completed_live_run_chat_falls_back_to_own_documents_not_hr_policy(
    tmp_path, monkeypatch
):
    from forgeai.schemas import AgentDefinition, RetrievalConfig
    from forgeai.store import save_yaml

    monkeypatch.setattr(api, "_STATE_DIR", tmp_path / "web-state")
    monkeypatch.setattr(api, "_RUN_LIMIT", 2)
    monkeypatch.setattr(api, "_replay_only", lambda: False)
    monkeypatch.setattr(api, "_RUNS", {})

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "paper.txt").write_text(
        "Event bottlenecks occur at narrow doorways in TwoRoom navigation.",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    save_yaml(
        out_dir / "agent.yaml",
        AgentDefinition(
            name="paper-agent",
            system_prompt="Answer from paper.",
            doc_folder=docs_dir,
            retrieval=RetrievalConfig(
                chunk_size=120,
                overlap=10,
                top_k=3,
            ),
            model="test-model",
        ),
    )
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "retrieval:\n  embedding_backend: hashing\n  minimum_relevance: 0.01\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FORGEAI_CONFIG", str(config_file))

    run_id = "live-run-1"
    with api._RUNS_LOCK:
        record = api.RunRecord(
            run_id=run_id,
            owner_key="",
            root_dir=tmp_path,
            docs_dir=docs_dir,
            output_dir=out_dir,
            mode="live",
            done=True,
        )
        api._RUNS[run_id] = record

    monkeypatch.setattr(
        api,
        "_live_chat",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(LLMError("429 Too Many Requests")),
    )

    with TestClient(api.app) as client:
        # Match FastAPI TestClient's client.host ("testclient") hash.
        import hashlib

        with api._RUNS_LOCK:
            record.owner_key = hashlib.sha256(b"testclient").hexdigest()

        response = client.post(
            "/api/chat",
            json={"run_id": run_id, "question": "What happens at narrow doorways?"},
        )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["mode"] == "live"
    assert "TwoRoom navigation" in payload["answer"]["answer"]
    assert payload["fallback_reason"]
    assert record.mode == "live"
    assert record.demo_id is None


def test_quota_enforces_cookie_across_ip_change_and_recovers_run_after_restart(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(api, "_STATE_DIR", tmp_path / "web-state")
    monkeypatch.setattr(api, "_RUN_LIMIT", 1)
    monkeypatch.setattr(api, "_GLOBAL_RUN_LIMIT", 10)
    monkeypatch.setattr(api, "_replay_only", lambda: False)
    monkeypatch.setattr(api, "_RUNS", {})
    monkeypatch.setattr(
        api,
        "run_pipeline",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(LLMError("timeout")),
    )

    with TestClient(api.app) as client:
        first_quota = client.get(
            "/api/quota",
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert first_quota.status_code == 200
        assert "forgeai_cid" in first_quota.cookies

        created = client.post(
            "/api/runs",
            headers={"X-Forwarded-For": "203.0.113.10"},
            data={"brief": "Build a grounded policy assistant."},
            files=[("documents", ("policy.txt", b"Leave policy fact.", "text/plain"))],
        )
        assert created.status_code == 202
        run_id = created.json()["id"]

        record = api._RUNS[run_id]
        deadline = time.monotonic() + 3
        while not record.done and time.monotonic() < deadline:
            time.sleep(0.02)
        assert record.done

        # Spoofing a different IP in the same browser still hits the signed cookie quota.
        spoofed_quota = client.get(
            "/api/quota",
            headers={"X-Forwarded-For": "198.51.100.88"},
        )
        assert spoofed_quota.json()["remaining"] == 0
        blocked = client.post(
            "/api/runs",
            headers={"X-Forwarded-For": "198.51.100.88"},
            data={"brief": "Build another assistant."},
            files=[("documents", ("policy.txt", b"Leave policy fact.", "text/plain"))],
        )
        assert blocked.status_code == 429

        # Clearing in-memory _RUNS simulates a server restart; run_meta.json recovers it.
        api._RUNS.clear()
        recovered = client.get(
            f"/api/runs/{run_id}",
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert recovered.status_code == 200
        assert recovered.json()["id"] == run_id
