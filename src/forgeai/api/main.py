"""FastAPI application for live runs, demo replay, and chat."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import tempfile
import threading
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from forgeai.config import load_config
from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.loaders import DocumentLoadError, load_folder
from forgeai.llm import LLMClient, LLMError
from forgeai.pipeline import ProgressCallback, run_pipeline
from forgeai.runner.agent_runner import AgentRunner
from forgeai.schemas import (
    AgentDefinition,
    DocDigestBundle,
    EvalSetReport,
    EvaluationReport,
    GroundabilityReport,
    OptimizationReport,
    OutputSource,
    Requirements,
    RunReport,
)
from forgeai.store import load_json, load_yaml

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEMO_DIRS = {
    "hr_policy": _REPO_ROOT / "runs" / "hr_policy",
    "ship_spares": _REPO_ROOT / "runs" / "ship_spares",
    "unseen_test": _REPO_ROOT / "runs" / "unseen_test",
}
_ALLOWED_SUFFIXES = {".pdf", ".csv", ".txt", ".md"}
_STAGE_NAMES = (
    ("intake", "Intake"),
    ("guard", "Guard"),
    ("generate", "Generate"),
    ("evalgen", "Eval-gen"),
    ("judge", "Judge"),
    ("optimize", "Optimize"),
    ("report", "Report"),
)
_MAX_FILE_BYTES = 10 * 1024 * 1024
_MAX_TOTAL_UPLOAD_BYTES = 24 * 1024 * 1024
_MAX_DOCS = 8
_MAX_CHUNKS = 1200
_MAX_BRIEF_CHARS = 12_000
_CHECKPOINT_TIMEOUT_SECONDS = 1800
_EVENT_POLL_SECONDS = 0.2
_STATE_DIR = Path(
    os.getenv("FORGEAI_WEB_STATE_DIR", str(_REPO_ROOT / "runs" / "web"))
).resolve()
_RUN_LIMIT = int(os.getenv("LIVE_RUNS_PER_IP_PER_DAY", "3"))
if _RUN_LIMIT < 1:
    raise ValueError("LIVE_RUNS_PER_IP_PER_DAY must be at least one.")
_GLOBAL_RUN_LIMIT = int(os.getenv("GLOBAL_LIVE_RUNS_PER_DAY", "30"))
_CLIENT_COOKIE_NAME = "forgeai_cid"


class ChatRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=2000)


class RequirementsCheckpointRequest(BaseModel):
    approved: bool
    requirements: Requirements | None = None


@dataclass
class RunRecord:
    run_id: str
    owner_key: str
    root_dir: Path
    docs_dir: Path
    output_dir: Path
    events: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: bool = False
    mode: str = "live"
    demo_id: str | None = None
    error: str | None = None
    fallback_reason: str | None = None
    human_checkpoint: bool = False
    budget_tokens: int | None = None
    budget_seconds: float | None = None
    pending_requirements: dict[str, Any] | None = None
    checkpoint_decision: RequirementsCheckpointRequest | None = None
    checkpoint_event: threading.Event = field(default_factory=threading.Event)

    def emit(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events.append({"id": len(self.events) + 1, **event})


_RUNS: dict[str, RunRecord] = {}
_RUNS_LOCK = threading.Lock()

app = FastAPI(
    title="ForgeAI",
    description="Agent factory with observable runs, replay demos, and grounded chat.",
    version="0.1.0",
)


@app.api_route("/api/health", methods=["GET", "HEAD"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(_REPO_ROOT / "web" / "public" / "favicon.svg")


@app.get("/api/quota")
def quota(request: Request, response: Response) -> dict[str, int | bool]:
    ip_key = _request_key(request)
    cid_key, new_cookie = _client_cookie_key(request)
    if new_cookie is not None:
        response.set_cookie(
            _CLIENT_COOKIE_NAME,
            new_cookie,
            max_age=86_400 * 30,
            httponly=True,
            samesite="lax",
        )
    keys = [ip_key, cid_key] if cid_key else [ip_key]
    used = max(_quota_used(key) for key in keys)
    global_used = _quota_used("global:all")
    global_remaining = max(0, max(_RUN_LIMIT, _GLOBAL_RUN_LIMIT) - global_used)
    replay_only = _replay_only()
    remaining = (
        0
        if replay_only
        else min(max(0, _RUN_LIMIT - used), global_remaining)
    )
    return {
        "limit": _RUN_LIMIT,
        "used": used,
        "remaining": remaining,
        "replay_only": replay_only,
    }


@app.get("/api/demos")
def list_demos() -> list[dict[str, Any]]:
    demos: list[dict[str, Any]] = []
    for demo_id, folder in _DEMO_DIRS.items():
        report = load_json(folder / "report.json", RunReport)
        evalset = load_json(folder / "evalset.json", EvalSetReport)
        demos.append(
            {
                "id": demo_id,
                "name": _demo_title(demo_id),
                "mode": "replay",
                "score": report.scorecard.final_score,
                "passed": report.scorecard.final_passed,
                "case_count": report.scorecard.case_count,
                "remaining_failures": len(report.remaining_failures),
                "canary_accuracy": report.judge_reliability.canary_accuracy,
                "disagreement_rate": report.judge_reliability.disagreement_rate,
                "case_counts": evalset.type_counts,
            }
        )
    return demos


@app.get("/api/demos/{demo_id}")
def get_demo(demo_id: str) -> dict[str, Any]:
    folder = _DEMO_DIRS.get(demo_id)
    if folder is None:
        raise HTTPException(status_code=404, detail="Demo not found.")
    return _load_run_payload(folder, mode="replay", run_id=demo_id)


@app.post("/api/runs", status_code=202)
async def create_run(
    request: Request,
    response: Response,
    brief: str = Form(..., min_length=5, max_length=_MAX_BRIEF_CHARS),
    documents: list[UploadFile] = File(...),
    human_checkpoint: bool = Form(False),
    budget_tokens: int | None = Form(None, ge=1),
    budget_seconds: float | None = Form(None, gt=0),
) -> dict[str, Any]:
    if _replay_only():
        raise HTTPException(
            status_code=503,
            detail="Live runs are disabled. Choose a committed demo in Replay mode.",
        )
    if not documents or len(documents) > _MAX_DOCS:
        raise HTTPException(
            status_code=413,
            detail=f"Upload between 1 and {_MAX_DOCS} supported documents.",
        )

    uploaded: list[tuple[str, bytes]] = []
    total_bytes = 0
    names: set[str] = set()
    for item in documents:
        filename = _safe_filename(item.filename or "")
        suffix = Path(filename).suffix.lower()
        if not filename or suffix not in _ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail="Documents must be PDF, CSV, TXT, or Markdown files.",
            )
        if filename in names:
            raise HTTPException(status_code=422, detail="Document filenames must be unique.")
        names.add(filename)
        content = await item.read(_MAX_FILE_BYTES + 1)
        if len(content) > _MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} exceeds the {_MAX_FILE_BYTES // (1024 * 1024)} MB file limit.",
            )
        total_bytes += len(content)
        if total_bytes > _MAX_TOTAL_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Combined document uploads exceed the 24 MB limit.",
            )
        uploaded.append((filename, content))

    config = load_config(os.getenv("FORGEAI_CONFIG"))
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=_STATE_DIR,
        prefix=".validate-",
    ) as validation_dir:
        validation_docs = Path(validation_dir)
        for filename, content in uploaded:
            (validation_docs / filename).write_bytes(content)
        try:
            loaded = load_folder(validation_docs)
            chunk_count = sum(
                len(
                    chunk_document(
                        document,
                        config.retrieval.chunk_size,
                        config.retrieval.overlap,
                    )
                )
                for document in loaded
            )
        except DocumentLoadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if chunk_count > _MAX_CHUNKS:
        raise HTTPException(
            status_code=413,
            detail=f"Documents create {chunk_count} chunks; the maximum is {_MAX_CHUNKS}.",
        )

    owner_key = _request_key(request)
    cid_key, new_cookie = _client_cookie_key(request)
    if new_cookie is not None:
        response.set_cookie(
            _CLIENT_COOKIE_NAME,
            new_cookie,
            max_age=86_400 * 30,
            httponly=True,
            samesite="lax",
        )
    extra_keys = [cid_key] if cid_key else []
    remaining = _consume_quota(owner_key, extra_keys=extra_keys, check_global=True)
    if remaining is None:
        raise HTTPException(
            status_code=429,
            detail="Daily live-run limit reached. Continue in Replay mode tomorrow.",
            headers={"Retry-After": _seconds_until_utc_day_end()},
        )

    run_id = uuid4().hex
    root_dir = (_STATE_DIR / run_id).resolve()
    docs_dir = root_dir / "documents"
    output_dir = root_dir / "output"
    docs_dir.mkdir(parents=True, exist_ok=False)
    for filename, content in uploaded:
        (docs_dir / filename).write_bytes(content)

    record = RunRecord(
        run_id=run_id,
        owner_key=owner_key,
        root_dir=root_dir,
        docs_dir=docs_dir,
        output_dir=output_dir,
        human_checkpoint=human_checkpoint,
        budget_tokens=budget_tokens,
        budget_seconds=budget_seconds,
    )
    record.emit({"type": "status", "status": "queued", "mode": "live"})
    _save_run_meta(record)
    with _RUNS_LOCK:
        _RUNS[run_id] = record
    asyncio.create_task(_execute_run(record, brief, config_path=os.getenv("FORGEAI_CONFIG")))
    return {
        "id": run_id,
        "mode": "live",
        "human_checkpoint": human_checkpoint,
        "events_url": f"/api/runs/{run_id}/events",
        "remaining_live_runs": remaining,
        "limits": {
            "max_file_bytes": _MAX_FILE_BYTES,
            "max_documents": _MAX_DOCS,
            "max_chunks": _MAX_CHUNKS,
        },
    }


@app.post("/api/runs/{run_id}/checkpoint")
def decide_requirements_checkpoint(
    run_id: str,
    request: Request,
    body: RequirementsCheckpointRequest,
) -> dict[str, str]:
    record = _get_owned_run(run_id, request)
    if body.approved != (body.requirements is not None):
        raise HTTPException(
            status_code=422,
            detail="Approved checkpoints require edited requirements; rejection must omit them.",
        )
    with record.lock:
        if (
            not record.human_checkpoint
            or record.done
            or record.pending_requirements is None
            or record.checkpoint_decision is not None
        ):
            raise HTTPException(status_code=409, detail="No requirements checkpoint is pending.")
        record.checkpoint_decision = body
    record.checkpoint_event.set()
    record.emit({"type": "checkpoint_decision", "approved": body.approved})
    return {"status": "approved" if body.approved else "rejected"}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str, request: Request) -> dict[str, Any]:
    record = _get_owned_run(run_id, request)
    if record.mode == "replay" and record.demo_id:
        return _load_run_payload(
            _DEMO_DIRS[record.demo_id],
            mode="replay",
            run_id=run_id,
            fallback_reason=record.fallback_reason,
        )
    if not record.done:
        return {
            "id": record.run_id,
            "mode": "live",
            "status": "running",
            "error": None,
        }
    if record.error:
        raise HTTPException(status_code=502, detail=record.error)
    return _load_run_payload(record.output_dir, mode="live", run_id=record.run_id)


@app.get("/api/runs/{run_id}/events")
async def stream_run_events(
    run_id: str,
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    record = _get_owned_run(run_id, request)
    try:
        cursor = int(last_event_id or 0)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Last-Event-ID must be an integer.") from exc
    if cursor < 0:
        raise HTTPException(status_code=400, detail="Last-Event-ID cannot be negative.")

    async def event_stream():
        nonlocal cursor
        while True:
            if await request.is_disconnected():
                return
            with record.lock:
                pending = [event for event in record.events if event["id"] > cursor]
                done = record.done
            for event in pending:
                cursor = event["id"]
                yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            if done and not pending:
                terminal = {"type": "complete", "mode": record.mode}
                yield f"data: {json.dumps(terminal)}\n\n"
                return
            await asyncio.sleep(_EVENT_POLL_SECONDS)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat")
async def chat(request: Request, body: ChatRequest) -> dict[str, Any]:
    if body.run_id in _DEMO_DIRS:
        return _replay_chat(_DEMO_DIRS[body.run_id], body.question, body.run_id)

    record = _get_owned_run(body.run_id, request)
    if record.mode == "replay" and record.demo_id:
        replay_dir = (
            record.output_dir
            if (record.output_dir / "evalset.json").is_file()
            else _DEMO_DIRS[record.demo_id]
        )
        return _replay_chat(
            replay_dir,
            body.question,
            body.run_id,
            fallback_reason=record.fallback_reason,
        )
    if not record.done:
        raise HTTPException(status_code=409, detail="Wait for the live run to finish.")
    if record.error:
        raise HTTPException(status_code=502, detail=record.error)
    if _replay_only():
        return _replay_chat(record.output_dir, body.question, body.run_id)

    try:
        result = await asyncio.to_thread(
            _live_chat,
            record.output_dir / "agent.yaml",
            record.docs_dir,
            body.question,
        )
        return {"run_id": body.run_id, "mode": "live", **result}
    except Exception as exc:
        logger.exception("Live chat failed run_id=%s", body.run_id)
        if (record.output_dir / "agent.yaml").is_file():
            try:
                return await asyncio.to_thread(
                    _live_chat_fallback,
                    record,
                    body.question,
                    _safe_error_message(exc),
                )
            except Exception:
                logger.exception("Extractive chat fallback failed run_id=%s", body.run_id)
        if not _is_provider_failure(exc):
            raise HTTPException(status_code=502, detail="Chat failed. Try a replay demo.") from exc
        _switch_to_replay(record, str(exc))
        return _replay_chat(
            _DEMO_DIRS[record.demo_id or "hr_policy"],
            body.question,
            body.run_id,
            fallback_reason=record.fallback_reason,
        )


_DIST_ASSETS = _REPO_ROOT / "web" / "dist" / "assets"
if _DIST_ASSETS.is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST_ASSETS), name="assets")


@app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
def serve_frontend(full_path: str) -> FileResponse:
    del full_path
    dist = _REPO_ROOT / "web" / "dist"
    index = dist / "index.html"
    if not index.is_file():
        raise HTTPException(
            status_code=503,
            detail="Frontend assets are not built. Run `make web-build` first.",
        )
    return FileResponse(index)


async def _execute_run(
    record: RunRecord,
    brief: str,
    *,
    config_path: str | None,
) -> None:
    brief_path = record.root_dir / "brief.txt"
    brief_path.write_text(brief, encoding="utf-8")
    record.emit({"type": "status", "status": "running", "mode": "live"})

    def approve_requirements(
        requirements: Requirements,
        groundability: GroundabilityReport,
    ) -> Requirements:
        with record.lock:
            record.pending_requirements = {
                "requirements": requirements.model_dump(mode="json"),
                "groundability": groundability.model_dump(mode="json"),
            }
            record.checkpoint_decision = None
            record.checkpoint_event.clear()
        record.emit(
            {
                "type": "requirements_checkpoint",
                **record.pending_requirements,
            }
        )
        if not record.checkpoint_event.wait(timeout=_CHECKPOINT_TIMEOUT_SECONDS):
            with record.lock:
                record.pending_requirements = None
            raise RuntimeError("Requirements approval timed out after 30 minutes.")
        with record.lock:
            decision = record.checkpoint_decision
            record.pending_requirements = None
            record.checkpoint_decision = None
        if decision is None or not decision.approved or decision.requirements is None:
            raise RuntimeError("Requirements were not approved; stopping before generation.")
        return decision.requirements

    try:
        progress: ProgressCallback = record.emit
        report = await asyncio.to_thread(
            run_pipeline,
            brief_path,
            record.docs_dir,
            record.output_dir,
            auto=True,
            config_path=config_path,
            progress_callback=progress,
            budget_tokens=record.budget_tokens,
            budget_seconds=record.budget_seconds,
            human_checkpoint=record.human_checkpoint,
            requirements_approver=(
                approve_requirements if record.human_checkpoint else None
            ),
        )
        record.emit(
            {
                "type": "result",
                "score": report.scorecard.final_score,
                "passed": report.scorecard.final_passed,
                "case_count": report.scorecard.case_count,
            }
        )
    except Exception as exc:
        logger.exception("Live pipeline failed run_id=%s", record.run_id)
        if _is_provider_failure(exc):
            _switch_to_replay(record, str(exc))
        else:
            record.error = str(exc)
            record.emit({"type": "error", "message": _safe_error_message(exc)})
    finally:
        record.done = True
        _save_run_meta(record)


def _switch_to_replay(record: RunRecord, reason: str) -> None:
    record.mode = "replay"
    record.demo_id = "hr_policy"
    record.fallback_reason = _safe_error_message(reason)
    record.error = None
    record.emit(
        {
            "type": "fallback",
            "mode": "replay",
            "demo_id": record.demo_id,
            "message": (
                "The local model service was unavailable. Showing the committed "
                "HR Policy replay instead of presenting a partial live run."
            ),
            "reason": record.fallback_reason,
        }
    )


def _live_chat(agent_path: Path, docs_dir: Path, question: str) -> dict[str, Any]:
    config = load_config(os.getenv("FORGEAI_CONFIG"))
    with LLMClient(config.llm) as llm:
        runner = AgentRunner.from_file(
            agent_path,
            doc_folder=docs_dir,
            llm=llm,
            config_path=Path(os.environ["FORGEAI_CONFIG"])
            if os.getenv("FORGEAI_CONFIG")
            else None,
        )
        answer = runner.answer(question)
    return {
        "question": question,
        "answer": answer.model_dump(mode="json"),
        "retrieved_chunks": [
            chunk.model_dump(mode="json") for chunk in runner.last_retrieved_chunks
        ],
        "tool_calls": runner.last_tool_calls,
        "available_tools": [tool.name for tool in runner.definition.tools],
        "output_contract": runner.output_schema,
    }


def _live_chat_fallback(
    record: RunRecord,
    question: str,
    reason: str,
) -> dict[str, Any]:
    if (record.output_dir / "evalset.json").is_file() and (
        record.output_dir / "judge_report.json"
    ).is_file():
        try:
            saved = _replay_chat(
                record.output_dir,
                question,
                record.run_id,
                fallback_reason=reason,
            )
            answer_text = str(saved.get("answer", {}).get("answer", ""))
            if answer_text and not answer_text.startswith(
                ("LLM request failed:", "Agent output violates", "Agent returned invalid")
            ):
                return saved
        except HTTPException:
            pass

    config_env = os.getenv("FORGEAI_CONFIG")
    config = load_config(config_env)
    with LLMClient(config.llm) as llm:
        runner = AgentRunner.from_file(
            record.output_dir / "agent.yaml",
            doc_folder=record.docs_dir,
            llm=llm,
            config_path=Path(config_env) if config_env else None,
        )
    hits = runner.retriever.retrieve(question)
    relevant = [hit for hit in hits if hit.score >= runner.minimum_relevance]
    if not relevant:
        return {
            "run_id": record.run_id,
            "mode": "live",
            "fallback_reason": reason,
            "question": question,
            "answer": {
                "answer": "I cannot answer that from the supplied documents.",
                "sources": [],
                "refused": True,
                "refusal_reason": "No sufficiently relevant supporting excerpt was retrieved.",
            },
            "retrieved_chunks": [],
            "tool_calls": [],
            "tool_calls_captured": False,
            "available_tools": [tool.name for tool in runner.definition.tools],
            "output_contract": runner.output_schema,
        }

    top_chunks = [hit.chunk for hit in relevant[:3]]
    excerpts = "\n\n".join(
        f"[{chunk.doc} · {chunk.id}]\n{' '.join(chunk.text.split())[:650]}"
        for chunk in top_chunks
    )
    return {
        "run_id": record.run_id,
        "mode": "live",
        "fallback_reason": reason,
        "question": question,
        "answer": {
            "answer": f"Retrieval-grounded excerpts from your documents:\n\n{excerpts}",
            "sources": [
                OutputSource(doc=chunk.doc, chunk_id=chunk.id).model_dump(mode="json")
                for chunk in top_chunks
            ],
            "refused": False,
            "refusal_reason": None,
        },
        "retrieved_chunks": [chunk.model_dump(mode="json") for chunk in top_chunks],
        "tool_calls": [],
        "tool_calls_captured": False,
        "available_tools": [tool.name for tool in runner.definition.tools],
        "output_contract": runner.output_schema,
    }


def _replay_chat(
    folder: Path,
    question: str,
    run_id: str,
    *,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    payload = _load_run_payload(folder, mode="replay", run_id=run_id)
    normalized = " ".join(question.split()).casefold()
    case = next(
        (
            item
            for item in payload["evalset"]["cases"]
            if " ".join(item["question"].split()).casefold() == normalized
        ),
        None,
    )
    if case is None:
        suggestions = [item["question"] for item in payload["evalset"]["cases"][:8]]
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Replay chat uses saved evaluation questions; choose one below.",
                "suggestions": suggestions,
            },
        )
    result = next(
        (
            item
            for item in payload["evaluation"]["case_results"]
            if item["case_id"] == case["id"]
        ),
        None,
    )
    if result is None:
        raise HTTPException(status_code=500, detail="Replay case result is missing.")
    return {
        "run_id": run_id,
        "mode": "replay",
        "fallback_reason": fallback_reason,
        "question": case["question"],
        "answer": {
            "answer": result["agent_answer"]
            or result["agent_error"]
            or "No valid agent answer was recorded for this case.",
            "sources": [],
            "refused": case["should_refuse"],
            "refusal_reason": None,
        },
        "retrieved_chunks": result["retrieved_chunks"],
        "tool_calls": [],
        "tool_calls_captured": False,
        "available_tools": [
            tool["name"] for tool in payload["definition"]["tools"]
        ],
        "output_contract": payload["definition"]["output_contract"],
        "evaluation": {
            "deterministic": result["deterministic"],
            "llm_judge": result["llm_judge"],
            "final": result["final"],
            "failure_category": result["failure_category"],
        },
    }


def _load_run_payload(
    folder: Path,
    *,
    mode: str,
    run_id: str,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    try:
        report = load_json(folder / "report.json", RunReport)
        digest = load_json(folder / "digest.json", DocDigestBundle)
        evalset = load_json(folder / "evalset.json", EvalSetReport)
        evaluation = load_json(folder / "judge_report.json", EvaluationReport)
        optimization = load_json(folder / "optimization.json", OptimizationReport)
        definition = load_yaml(folder / "agent.yaml", AgentDefinition)
        groundability = load_json(folder / "groundability.json", GroundabilityReport)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="Run artifacts are incomplete.") from exc
    return {
        "id": run_id,
        "mode": mode,
        "fallback_reason": fallback_reason,
        "report": report.model_dump(mode="json"),
        "digest": digest.model_dump(mode="json"),
        "evalset": evalset.model_dump(mode="json"),
        "evaluation": evaluation.model_dump(mode="json"),
        "optimization": optimization.model_dump(mode="json"),
        "definition": definition.model_dump(mode="json"),
        "groundability": groundability.model_dump(mode="json"),
    }


def _get_owned_run(run_id: str, request: Request) -> RunRecord:
    with _RUNS_LOCK:
        record = _RUNS.get(run_id)
    if record is None:
        record = _load_run_meta(run_id)
        if record is not None:
            with _RUNS_LOCK:
                _RUNS[run_id] = record
    if record is None or record.owner_key != _request_key(request):
        raise HTTPException(status_code=404, detail="Run not found.")
    return record


def _save_run_meta(record: RunRecord) -> None:
    try:
        record.root_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": record.run_id,
            "owner_key": record.owner_key,
            "mode": record.mode,
            "demo_id": record.demo_id,
            "error": record.error,
            "fallback_reason": record.fallback_reason,
            "done": record.done,
            "human_checkpoint": record.human_checkpoint,
            "budget_tokens": record.budget_tokens,
            "budget_seconds": record.budget_seconds,
        }
        (record.root_dir / "run_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Could not persist run metadata for %s: %s", record.run_id, exc)


def _load_run_meta(run_id: str) -> RunRecord | None:
    if not run_id.isalnum():
        return None
    root_dir = (_STATE_DIR / run_id).resolve()
    meta_path = root_dir / "run_meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return RunRecord(
            run_id=str(meta["run_id"]),
            owner_key=str(meta["owner_key"]),
            root_dir=root_dir,
            docs_dir=root_dir / "documents",
            output_dir=root_dir / "output",
            done=bool(meta.get("done", False)),
            mode=str(meta.get("mode", "live")),
            demo_id=meta.get("demo_id"),
            error=meta.get("error"),
            fallback_reason=meta.get("fallback_reason"),
            human_checkpoint=bool(meta.get("human_checkpoint", False)),
            budget_tokens=meta.get("budget_tokens"),
            budget_seconds=meta.get("budget_seconds"),
        )
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _safe_filename(filename: str) -> str:
    normalized = filename.replace("\\", "/").split("/")[-1].strip()
    if normalized in {"", ".", ".."} or "\x00" in normalized:
        return ""
    return normalized


def _request_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    address = (
        forwarded
        or request.headers.get("x-real-ip", "").strip()
        or (request.client.host if request.client else "")
        or "unknown"
    )
    return hashlib.sha256(address.encode("utf-8")).hexdigest()


def _quota_db() -> sqlite3.Connection:
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(_STATE_DIR / "rate_limits.sqlite3", timeout=10)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS live_runs ("
        "ip_hash TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL, "
        "PRIMARY KEY (ip_hash, day))"
    )
    return connection


def _quota_secret() -> bytes:
    configured = os.getenv("FORGEAI_QUOTA_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    secret_path = _STATE_DIR / ".quota_secret"
    if secret_path.is_file():
        existing = secret_path.read_text(encoding="utf-8").strip()
        if existing:
            return existing.encode("utf-8")
    generated = secrets.token_hex(32)
    try:
        secret_path.write_text(generated, encoding="utf-8")
    except OSError:
        pass
    return generated.encode("utf-8")


def _client_cookie_key(request: Request) -> tuple[str | None, str | None]:
    secret = _quota_secret()
    token = request.cookies.get(_CLIENT_COOKIE_NAME, "")
    if "." in token:
        raw_id, _, signature = token.partition(".")
        expected = hmac.new(secret, raw_id.encode("utf-8"), hashlib.sha256).hexdigest()
        if raw_id and hmac.compare_digest(signature, expected):
            return f"cid:{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()}", None
    new_id = secrets.token_hex(16)
    new_sig = hmac.new(secret, new_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return (
        f"cid:{hashlib.sha256(new_id.encode('utf-8')).hexdigest()}",
        f"{new_id}.{new_sig}",
    )


def _quota_used(ip_hash: str) -> int:
    today = datetime.now(timezone.utc).date().isoformat()
    with closing(_quota_db()) as connection:
        row = connection.execute(
            "SELECT count FROM live_runs WHERE ip_hash = ? AND day = ?",
            (ip_hash, today),
        ).fetchone()
    return int(row[0]) if row else 0


def _consume_quota(
    ip_hash: str,
    *,
    extra_keys: Sequence[str] = (),
    check_global: bool = False,
) -> int | None:
    today = datetime.now(timezone.utc).date().isoformat()
    user_keys = list(dict.fromkeys([ip_hash, *extra_keys]))
    global_limit = max(_RUN_LIMIT, _GLOBAL_RUN_LIMIT)
    with closing(_quota_db()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        counts: dict[str, int] = {}
        for key in user_keys:
            row = connection.execute(
                "SELECT count FROM live_runs WHERE ip_hash = ? AND day = ?",
                (key, today),
            ).fetchone()
            counts[key] = int(row[0]) if row else 0
        if any(value >= _RUN_LIMIT for value in counts.values()):
            connection.rollback()
            return None
        global_used = 0
        if check_global:
            row = connection.execute(
                "SELECT count FROM live_runs WHERE ip_hash = ? AND day = ?",
                ("global:all", today),
            ).fetchone()
            global_used = int(row[0]) if row else 0
            if global_used >= global_limit:
                connection.rollback()
                return None
        for key in user_keys:
            connection.execute(
                "INSERT INTO live_runs (ip_hash, day, count) VALUES (?, ?, ?) "
                "ON CONFLICT(ip_hash, day) DO UPDATE SET count = excluded.count",
                (key, today, counts[key] + 1),
            )
        if check_global:
            connection.execute(
                "INSERT INTO live_runs (ip_hash, day, count) VALUES (?, ?, ?) "
                "ON CONFLICT(ip_hash, day) DO UPDATE SET count = excluded.count",
                ("global:all", today, global_used + 1),
            )
        connection.commit()
    max_user_used = max(counts.values()) + 1
    user_remaining = max(0, _RUN_LIMIT - max_user_used)
    if check_global:
        return min(user_remaining, max(0, global_limit - (global_used + 1)))
    return user_remaining


def _seconds_until_utc_day_end() -> str:
    now = datetime.now(timezone.utc)
    tomorrow = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() + 86_400
    return str(max(1, int(tomorrow - now.timestamp())))


def _replay_only() -> bool:
    return os.getenv("REPLAY_ONLY", "").strip().casefold() in {"1", "true", "yes"}


def _is_provider_failure(exc: BaseException) -> bool:
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, (LLMError, httpx.TransportError, httpx.HTTPStatusError)):
            return True
        message = str(current).casefold()
        if any(
            marker in message
            for marker in (
                "timed out",
                "timeout",
                "connection refused",
                "connection error",
                "429",
                "502",
                "503",
                "504",
                "rate limit",
                "service unavailable",
            )
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _safe_error_message(exc: BaseException | str) -> str:
    message = str(exc).replace("\n", " ").strip()
    return message[:500] if message else "The model service returned an unknown error."


def _demo_title(demo_id: str) -> str:
    return {
        "hr_policy": "HR Policy",
        "ship_spares": "Ship Spares",
        "unseen_test": "University Admissions",
    }[demo_id]


