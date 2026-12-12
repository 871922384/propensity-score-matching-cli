"""CSV loading, column inference and row preparation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

TREATMENT_CANDIDATES = ("treatment", "treated", "exposure", "group", "arm")
OUTCOME_CANDIDATES = ("outcome", "event", "y", "endpoint", "response")
ID_CANDIDATES = ("subject_id", "id", "patient_id", "record_id", "case_id")
RESERVED = {
    *TREATMENT_CANDIDATES,
    *OUTCOME_CANDIDATES,
    *ID_CANDIDATES,
    "ps",
    "propensity",
    "propensity_score",
    "logit_ps",
    "weight",
    "weights",
    "iptw",
    "matched",
    "match_set",
    "match_role",
    "match_distance",
}


def load_csv(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV, ignoring blank lines and ``#`` comment lines."""
    lines = [
        line
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{path} contains no data rows")
    reader = csv.DictReader(lines)
    header = list(reader.fieldnames or [])
    if not header:
        raise ValueError(f"{path} has no header")
    if len(set(header)) != len(header):
        raise ValueError("CSV header contains duplicate column names")
    rows = [dict(row) for row in reader]
    return header, rows


def _is_number(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True


def numeric_columns(rows: Sequence[Mapping[str, Any]], header: Sequence[str]) -> list[str]:
    columns = []
    for name in header:
        values = [row.get(name, "") for row in rows]
        if values and all(_is_number(v) for v in values):
            columns.append(name)
    return columns


def resolve_treatment(rows: Sequence[Mapping[str, Any]], header: Sequence[str], given: str | None) -> str:
    if given:
        if given not in header:
            raise ValueError(f"treatment column {given!r} not found")
        return given
    for candidate in TREATMENT_CANDIDATES:
        if candidate in header:
            return candidate
    raise ValueError(
        "could not infer a treatment column; pass --treatment (tried "
        + ", ".join(TREATMENT_CANDIDATES)
        + ")"
    )


def resolve_outcome(
    header: Sequence[str], given: str | None, *, required: bool
) -> str | None:
    if given:
        if given not in header:
            raise ValueError(f"outcome column {given!r} not found")
        return given
    for candidate in OUTCOME_CANDIDATES:
        if candidate in header:
            return candidate
    if required:
        raise ValueError("could not infer an outcome column; pass --outcome")
    return None


def resolve_covariates(
    rows: Sequence[Mapping[str, Any]],
    header: Sequence[str],
    given: str | None,
    *,
    treatment: str,
    outcome: str | None,
) -> list[str]:
    if given:
        names = [name.strip() for name in given.split(",") if name.strip()]
        missing = [name for name in names if name not in header]
        if missing:
            raise ValueError(f"covariates not found: {', '.join(missing)}")
        return names
    numeric = numeric_columns(rows, header)
    return [
        name
        for name in numeric
        if name not in RESERVED
        and name != treatment
        and name != outcome
        and not name.lower().endswith("_id")
        and not name.lower().startswith("outcome")
    ]


def prepare_rows(
    rows: Iterable[Mapping[str, Any]],
    required: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    """Drop rows with missing or non-numeric values in required columns."""
    clean: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        if all(_is_number(row.get(name, "")) for name in required):
            clean.append(dict(row))
        else:
            dropped += 1
    return clean, dropped


def to_float_rows(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str]
) -> list[dict[str, float]]:
    return [{name: float(row[name]) for name in columns} for row in rows]


def write_csv(path: str | Path, header: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
