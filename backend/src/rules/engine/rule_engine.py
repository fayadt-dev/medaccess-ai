"""
Generic deterministic rule engine.

Evaluates rules written as data (rules/rulesets/rules.json) against a
PatientState. The engine knows nothing medical: every rule, threshold and
source lives in the JSON file.

Three-valued logic
------------------
A condition is TRUE, FALSE or UNKNOWN. Missing information is never read as
"no": a rule whose condition depends on an unanswered question is
UNDETERMINED, and the result lists which concepts would settle it. The
questioning module can ask about them; the orientation service can treat an
undetermined emergency rule as a reason not to conclude.

    all: FALSE if any part is FALSE, else UNKNOWN if any is UNKNOWN, else TRUE
    any: TRUE if any part is TRUE, else UNKNOWN if any is UNKNOWN, else FALSE

Rule format
-----------
    {
      "id": "CHEST-002",
      "title": "...",
      "category": "chest_pain",          # or "any"
      "priority": 3,                     # higher is more urgent
      "outcome": "EMERGENCY_EVALUATION", # read by the orientation service
      "condition": { ... },
      "rationale": "...",
      "sources": [{"title": "...", "publisher": "...", "url": "...", "section": "..."}],
      "review_status": "UNREVIEWED"
    }

Conditions:

    {"all": [cond, ...]}
    {"any": [cond, ...]}
    {"fact": "<code>", "is": "present" | "absent"}
    {"fact": "<code>", "attribute": "<key>", "op": ">=", "value": 7}
    {"fact": "<code>", "duration_hours": {"op": ">=", "value": 72}}

Every fact condition accepts "context": "current_episode" (default) or
"past_history", and "qualifiers": {"site": "..."} to target one variant.

Must NOT: generate rules with an LLM, invent missing information, generate
questions, search healthcare providers.
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from core.models.patient_state import (
    Certainty,
    ClinicalFact,
    PatientState,
    Polarity,
    TemporalContext,
)

REVIEW_STATUSES = ("UNREVIEWED", "REVIEWED", "VALIDATED")

_OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


class RuleDefinitionError(ValueError):
    """A rule file is malformed. The message names the rule and the problem."""


class Truth(Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


class RuleStatus(Enum):
    TRIGGERED = "triggered"
    UNDETERMINED = "undetermined"
    NOT_TRIGGERED = "not_triggered"


@dataclass(frozen=True)
class Evidence:
    """A statement from the patient state that made a condition true."""

    code: str
    turn_index: int | None
    verbatim: str
    hedged: bool
    inferred: bool


@dataclass(frozen=True)
class Outcome:
    truth: Truth
    evidence: tuple[Evidence, ...] = ()
    missing: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FactCondition:
    """Base for conditions about one concept."""

    code: str
    context: TemporalContext = TemporalContext.CURRENT_EPISODE
    qualifiers: tuple[tuple[str, str], ...] = ()

    def facts(self, state: PatientState) -> list[ClinicalFact]:
        facts = state.facts_for(self.code, self.context, infer=True)
        if not self.qualifiers:
            return facts
        wanted = set(self.qualifiers)
        # The unqualified fact ("no knee pain at all") applies to every variant.
        return [f for f in facts if not f.key.qualifiers or wanted <= set(f.key.qualifiers)]

    def unknown(self) -> Outcome:
        return Outcome(Truth.UNKNOWN, missing=(self.code,))


@dataclass(frozen=True)
class IsCondition(FactCondition):
    expected: Polarity = Polarity.PRESENT

    def evaluate(self, state: PatientState, now: datetime) -> Outcome:
        facts = self.facts(state)
        present = [f for f in facts if f.polarity is Polarity.PRESENT]
        all_absent = bool(facts) and all(f.polarity is Polarity.ABSENT for f in facts)

        if self.expected is Polarity.PRESENT:
            if present:
                return Outcome(Truth.TRUE, evidence=tuple(_evidence(f) for f in present))
            return Outcome(Truth.FALSE) if all_absent else self.unknown()

        if present:
            return Outcome(Truth.FALSE)
        if all_absent:
            return Outcome(Truth.TRUE, evidence=tuple(_evidence(f) for f in facts))
        return self.unknown()


@dataclass(frozen=True)
class AttributeCondition(FactCondition):
    attribute: str = ""
    op: str = ">="
    value: Any = None

    def evaluate(self, state: PatientState, now: datetime) -> Outcome:
        facts = self.facts(state)
        present = [f for f in facts if f.polarity is Polarity.PRESENT]
        if not present:
            all_absent = bool(facts) and all(f.polarity is Polarity.ABSENT for f in facts)
            return Outcome(Truth.FALSE) if all_absent else self.unknown()

        compare = _OPERATORS[self.op]
        undecided = False
        for fact in present:
            attribute = fact.current.attributes.get(self.attribute)
            if attribute is None or attribute.normalized is None:
                undecided = True
                continue
            try:
                if compare(attribute.normalized, self.value):
                    return Outcome(Truth.TRUE, evidence=(_evidence(fact),))
            except TypeError:
                undecided = True
        return self.unknown() if undecided else Outcome(Truth.FALSE)


@dataclass(frozen=True)
class DurationCondition(FactCondition):
    """Compares how long a symptom has lasted with a threshold, in hours.

    Onsets are intervals, so the duration is too. ">= 72" is TRUE only if even
    the shortest compatible duration reaches 72 hours, FALSE if even the
    longest stays below, and UNKNOWN in between.
    """

    op: str = ">="
    hours: float = 0.0

    def evaluate(self, state: PatientState, now: datetime) -> Outcome:
        facts = self.facts(state)
        present = [f for f in facts if f.polarity is Polarity.PRESENT]
        if not present:
            all_absent = bool(facts) and all(f.polarity is Polarity.ABSENT for f in facts)
            return Outcome(Truth.FALSE) if all_absent else self.unknown()

        undecided = False
        for fact in present:
            shortest = fact.current.temporality.min_duration(now)
            longest = fact.current.temporality.max_duration(now)
            reaches = shortest is not None and shortest.total_seconds() / 3600 >= self.hours
            stays_below = longest is not None and longest.total_seconds() / 3600 < self.hours
            if (self.op == ">=" and reaches) or (self.op == "<" and stays_below):
                return Outcome(Truth.TRUE, evidence=(_evidence(fact),))
            if not (reaches or stays_below):
                undecided = True
        return self.unknown() if undecided else Outcome(Truth.FALSE)


@dataclass(frozen=True)
class AllCondition:
    parts: tuple[Any, ...]

    def evaluate(self, state: PatientState, now: datetime) -> Outcome:
        outcomes = [part.evaluate(state, now) for part in self.parts]
        if any(o.truth is Truth.FALSE for o in outcomes):
            return Outcome(Truth.FALSE)
        if any(o.truth is Truth.UNKNOWN for o in outcomes):
            return Outcome(Truth.UNKNOWN, missing=_merge(o.missing for o in outcomes))
        return Outcome(Truth.TRUE, evidence=_merge(o.evidence for o in outcomes))


@dataclass(frozen=True)
class AnyCondition:
    parts: tuple[Any, ...]

    def evaluate(self, state: PatientState, now: datetime) -> Outcome:
        outcomes = [part.evaluate(state, now) for part in self.parts]
        true = [o for o in outcomes if o.truth is Truth.TRUE]
        if true:
            return Outcome(Truth.TRUE, evidence=_merge(o.evidence for o in true))
        if any(o.truth is Truth.UNKNOWN for o in outcomes):
            return Outcome(Truth.UNKNOWN, missing=_merge(o.missing for o in outcomes))
        return Outcome(Truth.FALSE)


# ---------------------------------------------------------------------------
# Rules and results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    title: str
    publisher: str
    url: str
    section: str = ""


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    category: str
    priority: int
    outcome: str
    condition: Any = field(repr=False)
    rationale: str = ""
    sources: tuple[Source, ...] = ()
    review_status: str = "UNREVIEWED"

    def applies_to(self, category: str | None) -> bool:
        return category is None or self.category in ("any", category)


@dataclass(frozen=True)
class RuleResult:
    rule: Rule
    status: RuleStatus
    evidence: tuple[Evidence, ...] = ()
    missing: tuple[str, ...] = ()

    def explain(self) -> str:
        """One line a clinician can read: what fired, on what, or what is missing."""
        if self.status is RuleStatus.TRIGGERED:
            parts = []
            for item in self.evidence:
                where = f"turn {item.turn_index}" if item.turn_index is not None else "no turn"
                quote = f' "{item.verbatim}"' if item.verbatim else ""
                flags = "".join(
                    [" (hedged)" if item.hedged else "", " (inferred)" if item.inferred else ""]
                )
                parts.append(f"{item.code} [{where}]{quote}{flags}")
            return f"{self.rule.id} triggered: {self.rule.title}. Evidence: {'; '.join(parts)}"
        if self.status is RuleStatus.UNDETERMINED:
            return (
                f"{self.rule.id} undetermined: {self.rule.title}. "
                f"Missing: {', '.join(self.missing)}"
            )
        return f"{self.rule.id} not triggered."


@dataclass(frozen=True)
class RuleSet:
    rules: tuple[Rule, ...]
    terminology_version: str = ""

    def evaluate(
        self,
        state: PatientState,
        now: datetime,
        category: str | None = None,
    ) -> list[RuleResult]:
        """Evaluate every rule that applies to the category.

        Returned order: triggered rules by decreasing priority, then
        undetermined ones by decreasing priority, then the rest. `now` is
        injected so that the same log always gives the same result.
        """
        results = []
        for rule in self.rules:
            if not rule.applies_to(category):
                continue
            outcome = rule.condition.evaluate(state, now)
            status = {
                Truth.TRUE: RuleStatus.TRIGGERED,
                Truth.UNKNOWN: RuleStatus.UNDETERMINED,
                Truth.FALSE: RuleStatus.NOT_TRIGGERED,
            }[outcome.truth]
            results.append(RuleResult(rule, status, outcome.evidence, outcome.missing))
        order = list(RuleStatus)
        return sorted(results, key=lambda r: (order.index(r.status), -r.rule.priority, r.rule.id))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_rules(path: str | Path) -> RuleSet:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuleDefinitionError(f"{path}: invalid JSON: {error}") from error
    return parse_rules(payload)


def parse_rules(payload: dict[str, Any]) -> RuleSet:
    rules = []
    seen: set[str] = set()
    for raw in payload.get("rules", []):
        rule = _parse_rule(raw)
        if rule.id in seen:
            raise RuleDefinitionError(f"duplicate rule id {rule.id}")
        seen.add(rule.id)
        rules.append(rule)
    return RuleSet(tuple(rules), payload.get("terminology_version", ""))


def _parse_rule(raw: dict[str, Any]) -> Rule:
    rule_id = raw.get("id") or "<rule without id>"

    def fail(message: str) -> RuleDefinitionError:
        return RuleDefinitionError(f"rule {rule_id}: {message}")

    for key in ("id", "title", "category", "priority", "outcome", "condition", "sources"):
        if key not in raw:
            raise fail(f"missing '{key}'")
    if not isinstance(raw["priority"], int) or isinstance(raw["priority"], bool):
        raise fail("'priority' must be an integer")
    if not raw["sources"]:
        raise fail("every rule needs at least one source")
    status = raw.get("review_status", "UNREVIEWED")
    if status not in REVIEW_STATUSES:
        raise fail(f"unknown review_status '{status}'")

    try:
        sources = tuple(Source(**source) for source in raw["sources"])
    except TypeError as error:
        raise fail(f"malformed source: {error}") from error

    return Rule(
        id=raw["id"],
        title=raw["title"],
        category=raw["category"],
        priority=raw["priority"],
        outcome=raw["outcome"],
        condition=_parse_condition(raw["condition"], fail),
        rationale=raw.get("rationale", ""),
        sources=sources,
        review_status=status,
    )


def _parse_condition(raw: Any, fail: Callable[[str], Exception]) -> Any:
    if not isinstance(raw, dict):
        raise fail(f"condition must be an object, got {raw!r}")

    for key, cls in (("all", AllCondition), ("any", AnyCondition)):
        if key in raw:
            if set(raw) != {key} or not isinstance(raw[key], list) or not raw[key]:
                raise fail(f"'{key}' must be the only key and hold a non-empty list")
            return cls(tuple(_parse_condition(part, fail) for part in raw[key]))

    code = raw.get("fact")
    if not isinstance(code, str) or not code.isdigit():
        raise fail(f"'fact' must be a SNOMED code, got {code!r}")
    try:
        context = TemporalContext(raw.get("context", "current_episode"))
    except ValueError:
        raise fail(f"unknown context {raw.get('context')!r}") from None
    qualifiers = tuple(sorted(raw.get("qualifiers", {}).items()))
    common = {"code": code, "context": context, "qualifiers": qualifiers}

    if "is" in raw:
        if raw["is"] not in ("present", "absent"):
            raise fail(f"'is' must be 'present' or 'absent', got {raw['is']!r}")
        return IsCondition(**common, expected=Polarity[raw["is"].upper()])

    if "attribute" in raw:
        if raw.get("op") not in _OPERATORS:
            raise fail(f"unknown operator {raw.get('op')!r}")
        if "value" not in raw:
            raise fail("attribute condition needs a 'value'")
        return AttributeCondition(
            **common, attribute=raw["attribute"], op=raw["op"], value=raw["value"]
        )

    if "duration_hours" in raw:
        spec = raw["duration_hours"]
        if spec.get("op") not in (">=", "<"):
            raise fail("duration_hours 'op' must be '>=' or '<'")
        if not isinstance(spec.get("value"), (int, float)):
            raise fail("duration_hours 'value' must be a number")
        return DurationCondition(**common, op=spec["op"], hours=float(spec["value"]))

    raise fail(f"cannot tell what this condition checks: {raw!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _evidence(fact: ClinicalFact) -> Evidence:
    assertion = fact.current
    return Evidence(
        code=fact.key.code,
        turn_index=assertion.provenance.turn_index,
        verbatim=assertion.provenance.verbatim,
        hedged=assertion.certainty is Certainty.HEDGED,
        inferred=assertion.inherited_from is not None,
    )


def _merge(groups) -> tuple:
    """Concatenate tuples, dropping duplicates while keeping the order."""
    merged: dict = {}
    for group in groups:
        for item in group:
            merged.setdefault(item, None)
    return tuple(merged)
