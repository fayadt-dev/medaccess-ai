"""
Medical orientation orchestration layer.

Combines the rule engine's results into one orientation signal with its
explanation. Deterministic: the same rule results always give the same
orientation, and no LLM is involved.

Levels, from least to most urgent:

    INSUFFICIENT_INFORMATION   an urgent rule could still apply; ask first
    STANDARD_CONSULTATION      no rule triggered and none left undetermined
    RAPID_MEDICAL_ASSESSMENT
    EMERGENCY_EVALUATION

These categories are not medically validated.

Decision
--------
1. The level is the most urgent outcome among TRIGGERED rules. A triggered
   rule counts even when its evidence is hedged or inferred: under-reacting
   is the worse error here, and the explanation flags it.
2. If no rule triggered but a rule more urgent than a standard consultation is
   UNDETERMINED, the level is INSUFFICIENT_INFORMATION: an unanswered
   question is never read as "no red flag".
3. Otherwise, STANDARD_CONSULTATION.

In every case, undetermined rules more urgent than the level reached are
reported in `could_escalate`, with the concepts that would settle them. A
RAPID result with an EMERGENCY rule still open is therefore not final.

Must NOT: depend on free-form LLM reasoning, ignore unknown information,
diagnose, prescribe treatment.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum

from core.models.patient_state import PatientState
from rules.engine.rule_engine import RuleResult, RuleSet, RuleStatus


class OrientationLevel(IntEnum):
    """Ordered by urgency, except INSUFFICIENT_INFORMATION which sits apart.

    The integer order is only used to compare rule outcomes;
    INSUFFICIENT_INFORMATION is never the outcome of a rule.
    """

    INSUFFICIENT_INFORMATION = 0
    STANDARD_CONSULTATION = 1
    RAPID_MEDICAL_ASSESSMENT = 2
    EMERGENCY_EVALUATION = 3


RULE_OUTCOMES = {
    "RAPID_MEDICAL_ASSESSMENT": OrientationLevel.RAPID_MEDICAL_ASSESSMENT,
    "EMERGENCY_EVALUATION": OrientationLevel.EMERGENCY_EVALUATION,
}


class UnknownOutcomeError(ValueError):
    """A rule names an outcome the orientation service does not know."""


@dataclass(frozen=True)
class OrientationResult:
    level: OrientationLevel
    triggered: tuple[RuleResult, ...]
    could_escalate: tuple[RuleResult, ...]

    @property
    def is_final(self) -> bool:
        """False while a more urgent rule is still undetermined."""
        return not self.could_escalate

    @property
    def missing_concepts(self) -> tuple[str, ...]:
        """Concepts whose answers could change the orientation, most urgent first."""
        seen: dict[str, None] = {}
        for result in self.could_escalate:
            for code in result.missing:
                seen.setdefault(code, None)
        return tuple(seen)

    def explanation(self) -> list[str]:
        lines = [f"Orientation: {self.level.name}"]
        if not self.triggered and not self.could_escalate:
            lines.append("No rule triggered and none left undetermined.")
        lines += [result.explain() for result in self.triggered]
        if any(e.hedged or e.inferred for r in self.triggered for e in r.evidence):
            lines.append("Some evidence is hedged or inferred: confirm with the patient.")
        lines += [f"Could escalate: {result.explain()}" for result in self.could_escalate]
        return lines


def orient(results: list[RuleResult]) -> OrientationResult:
    """Turn rule results into an orientation. Pure function."""
    triggered = [r for r in results if r.status is RuleStatus.TRIGGERED]
    undetermined = [r for r in results if r.status is RuleStatus.UNDETERMINED]

    if triggered:
        level = max(_level(r) for r in triggered)
    elif any(_level(r) > OrientationLevel.STANDARD_CONSULTATION for r in undetermined):
        level = OrientationLevel.INSUFFICIENT_INFORMATION
    else:
        level = OrientationLevel.STANDARD_CONSULTATION

    floor = max(level, OrientationLevel.STANDARD_CONSULTATION)
    could_escalate = [r for r in undetermined if _level(r) > floor]

    return OrientationResult(
        level=level,
        triggered=tuple(sorted(triggered, key=_by_urgency)),
        could_escalate=tuple(sorted(could_escalate, key=_by_urgency)),
    )


def assess(
    state: PatientState,
    rules: RuleSet,
    now: datetime,
    category: str | None = None,
) -> OrientationResult:
    """Evaluate the rules on a patient state and orient. `now` is injected."""
    return orient(rules.evaluate(state, now, category))


def _by_urgency(result: RuleResult) -> tuple[int, int, str]:
    return (-_level(result), -result.rule.priority, result.rule.id)


def _level(result: RuleResult) -> OrientationLevel:
    try:
        return RULE_OUTCOMES[result.rule.outcome]
    except KeyError:
        raise UnknownOutcomeError(
            f"rule {result.rule.id} has outcome '{result.rule.outcome}'; "
            f"expected one of {sorted(RULE_OUTCOMES)}"
        ) from None
