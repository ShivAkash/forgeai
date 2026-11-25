"""Deterministic allow rules for LLM-proposed agent tools."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from forgeai.ingest.loaders import LoadedDocument
from forgeai.schemas import SelectedTool

logger = logging.getLogger(__name__)

_CSV_INTENTS = (
    "lookup",
    "look up",
    "catalog",
    "catalogue",
    "price",
    "prices",
    "stock",
    "inventory",
    "part",
    "parts",
    "spare",
    "spares",
    "availability",
    "procurement",
)
_CALCULATION_INTENTS = (
    "calculate",
    "compute",
    "total",
    "sum",
    "cost",
    "costs",
    "quantity",
    "quantities",
    "conversion",
    "convert",
    "multiply",
    "average",
    "estimate",
    "budget",
    "total cost",
    "order cost",
    "how many",
)
_WEATHER_INTENTS = (
    "weather",
    "forecast",
    "temperature",
    "precipitation",
    "rain forecast",
    "voyage weather",
    "sea conditions",
)
_DATE_INTENTS = (
    "deadline",
    "due date",
    "today",
    "tomorrow",
    "current date",
    "date",
    "dates",
    "expiry",
    "expiration",
    "expires",
    "effective date",
    "date calculation",
)


def enforce_tool_rules(
    proposals: Sequence[SelectedTool],
    brief: str,
    documents: Sequence[LoadedDocument],
    *,
    available_tool_names: set[str],
) -> list[SelectedTool]:
    """Keep only proposals that pass the independent brief/document rules."""
    normalized_brief = _normalize(brief)
    has_csv = any(document.kind.casefold() == "csv" for document in documents)
    selected: list[SelectedTool] = []
    selected_names: set[str] = set()

    for proposal in proposals:
        name = proposal.name
        if name in selected_names:
            _log_veto(name, "duplicate proposal")
            continue
        selected_names.add(name)

        reason = _veto_reason(
            name,
            normalized_brief,
            has_csv=has_csv,
            available_tool_names=available_tool_names,
        )
        if reason:
            _log_veto(name, reason)
            continue

        justification = " ".join(proposal.justification.split())
        selected.append(
            SelectedTool(
                name=name,
                justification=justification
                or "Selected by the independent brief and document rules.",
            )
        )
    return selected


def _veto_reason(
    name: str,
    brief: str,
    *,
    has_csv: bool,
    available_tool_names: set[str],
) -> str | None:
    if name not in available_tool_names:
        return "tool is not present in the built-in registry"
    if name == "csv_lookup":
        if not has_csv:
            return "no CSV or tabular document is available"
        if not _mentions_any(brief, _CSV_INTENTS):
            return "brief has no catalogue, lookup, price, or stock intent"
    elif name == "calculator":
        if not _mentions_any(brief, _CALCULATION_INTENTS):
            return "brief does not imply numeric computation"
    elif name == "open_meteo":
        if not _mentions_any(brief, _WEATHER_INTENTS):
            return "brief has no weather, forecast, or voyage-weather intent"
    elif name == "current_date":
        if not _mentions_any(brief, _DATE_INTENTS):
            return "brief has no deadline, date, or expiry intent"
    else:
        return "tool has no independent selection rule"
    return None


def _mentions_any(text: str, phrases: Sequence[str]) -> bool:
    return any(
        re.search(rf"\b{re.escape(phrase)}\b", text) is not None
        for phrase in phrases
    )


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split())


def _log_veto(name: str, reason: str) -> None:
    logger.warning("Tool proposal vetoed: %s (%s)", name, reason)
