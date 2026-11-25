"""Search supplied CSV files without allowing model-controlled file paths."""

from __future__ import annotations

import csv
from pathlib import Path


def lookup_csv(folder: Path, query: str, max_results: int = 5) -> list[dict[str, str]]:
    if not query.strip():
        raise ValueError("CSV lookup query must not be empty")
    if not 1 <= max_results <= 20:
        raise ValueError("max_results must be between 1 and 20")
    terms = query.casefold().split()
    matches: list[dict[str, str]] = []
    for path in sorted(folder.glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                rendered = " ".join(
                    f"{key}: {value}" for key, value in row.items() if value is not None
                )
                if all(term in rendered.casefold() for term in terms):
                    matches.append({"source": path.name, **row})
                    if len(matches) >= max_results:
                        return matches
    return matches
