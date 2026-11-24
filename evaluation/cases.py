"""
Loading and validation of synthetic patient cases.

A case file follows data/schemas/patient_case.schema.json. Its ground-truth
facts use the same model as PatientState, and each one exposes the same
FactKey, so metrics can compare a case with an interview's resulting state
fact by fact.

Two levels of validation:

- the JSON schema checks the structure;
- `_check_semantics` checks what a JSON schema cannot express, such as two
  facts sharing the same identity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

from core.models.patient_state import (
    Certainty,
    FactKey,
    NoDataReason,
    Polarity,
    TemporalContext,
)

SCHEMA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "schemas" / "patient_case.schema.json"
)


class CaseValidationError(ValueError):
    """A case file is malformed. The message names the file and the problem."""


@dataclass(frozen=True)
class ExpectedFact:
    """One ground-truth fact of a case."""

    code: str
    temporal_context: TemporalContext = TemporalContext.CURRENT_EPISODE
    qualifiers: tuple[tuple[str, str], ...] = ()
    polarity: Polarity | None = None
    certainty: Certainty | None = None
    no_data_reason: NoDataReason | None = None
    attributes: dict[str, dict[str, Any]] = field(default_factory=dict, compare=False)
    onset_hours_ago: tuple[float, float] | None = None
    critical: bool = False
    display: str = ""

    @property
    def key(self) -> FactKey:
        """Same identity as a fact in PatientState."""
        return FactKey(
            code=self.code,
            temporal_context=self.temporal_context,
            qualifiers=self.qualifiers,
        )


@dataclass(frozen=True)
class PatientCase:
    case_id: str
    category: str
    terminology_version: str
    initial_statement: str
    ground_truth: tuple[ExpectedFact, ...]
    possible_answers: dict[str, str] = field(default_factory=dict, compare=False)
    review_status: str = "UNREVIEWED"

    @property
    def critical_facts(self) -> tuple[ExpectedFact, ...]:
        return tuple(fact for fact in self.ground_truth if fact.critical)


@lru_cache(maxsize=1)
def _schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def parse_case(payload: dict[str, Any], source: str = "<case>") -> PatientCase:
    """Validate a case already loaded as a dict and build a PatientCase."""
    errors = sorted(
        jsonschema.Draft202012Validator(_schema()).iter_errors(payload),
        key=lambda error: list(error.path),
    )
    if errors:
        first = errors[0]
        location = "/".join(str(part) for part in first.path) or "(root)"
        raise CaseValidationError(f"{source}: {location}: {first.message}")

    facts = tuple(_parse_fact(raw) for raw in payload["ground_truth"])
    _check_semantics(facts, source)

    return PatientCase(
        case_id=payload["case_id"],
        category=payload["category"],
        terminology_version=payload["terminology"]["version"],
        initial_statement=payload["initial_statement"],
        ground_truth=facts,
        possible_answers=dict(payload.get("possible_answers", {})),
        review_status=payload.get("metadata", {}).get("review_status", "UNREVIEWED"),
    )


def load_case(path: str | Path) -> PatientCase:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CaseValidationError(f"{path}: invalid JSON: {error}") from error
    return parse_case(payload, source=str(path))


def load_cases(directory: str | Path) -> list[PatientCase]:
    """Load every *.json case in a directory, sorted by case id.

    Fails on the first invalid file, and on two files sharing a case id.
    """
    cases = [load_case(path) for path in sorted(Path(directory).glob("*.json"))]
    seen: set[str] = set()
    for case in cases:
        if case.case_id in seen:
            raise CaseValidationError(f"{directory}: duplicate case_id {case.case_id}")
        seen.add(case.case_id)
    return sorted(cases, key=lambda case: case.case_id)


def _parse_fact(raw: dict[str, Any]) -> ExpectedFact:
    polarity = Polarity[raw["polarity"]] if "polarity" in raw else None
    onset = raw.get("onset_hours_ago")
    return ExpectedFact(
        code=raw["code"],
        temporal_context=TemporalContext(raw.get("temporal_context", "current_episode")),
        qualifiers=tuple(sorted(raw.get("qualifiers", {}).items())),
        polarity=polarity,
        certainty=Certainty[raw.get("certainty", "ASSERTED")] if polarity else None,
        no_data_reason=(
            NoDataReason[raw["no_data_reason"]] if "no_data_reason" in raw else None
        ),
        attributes=dict(raw.get("attributes", {})),
        onset_hours_ago=(onset["min"], onset["max"]) if onset else None,
        critical=raw.get("critical", False),
        display=raw.get("display", ""),
    )


def _check_semantics(facts: tuple[ExpectedFact, ...], source: str) -> None:
    keys: set[FactKey] = set()
    for fact in facts:
        if fact.key in keys:
            raise CaseValidationError(
                f"{source}: two ground-truth facts share the identity {fact.key}"
            )
        keys.add(fact.key)
        if fact.onset_hours_ago and fact.onset_hours_ago[0] > fact.onset_hours_ago[1]:
            raise CaseValidationError(
                f"{source}: fact {fact.code}: onset_hours_ago min exceeds max"
            )
