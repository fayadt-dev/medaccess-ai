"""
Information collection metrics.

Measure how accurately the system retrieves patient information compared with
a case's ground truth.

Matching rule
-------------
A ground-truth fact is *collected* when the patient state holds a fact with
the same FactKey (SNOMED code, temporal context, identity qualifiers) and the
same value:

- the same polarity, for a fact the patient can state (PRESENT / ABSENT);
- the same no-data reason, for a fact the patient cannot answer
  (ASKED_UNKNOWN, REFUSED, NOT_APPLICABLE).

Certainty is not compared here: getting "absent" right while losing the
patient's hedging is an uncertainty error, measured by uncertainty_metrics.

Qualifiers must match exactly. A state that only recorded "abdominal pain"
does not collect a ground truth of "abdominal pain, right lower quadrant":
the location is part of the information.

Facts inferred from a denied ancestor are ignored unless `count_inferred` is
set. By default the metric measures what was actually collected from the
patient, which is also what annotators write.

Each fact the state asserts (a polarity) counts as a claim for precision. A
recorded gap (NOT_ASKED, ASKED_UNKNOWN...) is not a claim. A claim without
qualifiers ("abdominal pain") is correct when the ground truth has that
concept with the same polarity at any site: it is vague, not invented, and is
already penalised in recall. Precision assumes the ground truth lists
everything the patient would say; a claim about a concept missing from it
counts as unsupported.

Metrics
-------
- recall:                  collected / ground-truth facts
- precision:               correct claims / claims
- f1
- critical_recall:         collected critical facts / critical facts
- critical_omission_rate:  critical facts with no fact at all for their key,
                           divided by critical facts. Unlike 1 - recall, a
                           critical fact recorded with the wrong value is not
                           an omission: the question was asked.

Ratios with an empty denominator are None rather than 0 or 1, so they cannot
silently improve or degrade an average.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from core.models.patient_state import ClinicalFact, FactKey, PatientState
from evaluation.cases import ExpectedFact, PatientCase


@dataclass(frozen=True)
class InformationResult:
    """Counts behind the metrics, plus the keys needed for error analysis."""

    case_id: str
    ground_truth_total: int
    collected: int
    claims_total: int
    correct_claims: int
    critical_total: int
    critical_collected: int
    critical_omitted: int
    missed: tuple[FactKey, ...] = field(default=(), compare=False)
    wrong_value: tuple[FactKey, ...] = field(default=(), compare=False)
    unsupported: tuple[FactKey, ...] = field(default=(), compare=False)

    @property
    def recall(self) -> float | None:
        return _ratio(self.collected, self.ground_truth_total)

    @property
    def precision(self) -> float | None:
        return _ratio(self.correct_claims, self.claims_total)

    @property
    def f1(self) -> float | None:
        return _f1(self.precision, self.recall)

    @property
    def critical_recall(self) -> float | None:
        return _ratio(self.critical_collected, self.critical_total)

    @property
    def critical_omission_rate(self) -> float | None:
        return _ratio(self.critical_omitted, self.critical_total)


def evaluate_case(
    case: PatientCase,
    state: PatientState,
    count_inferred: bool = False,
) -> InformationResult:
    """Compare one case's ground truth with the state the interview produced."""
    state_facts = _state_facts(case, state, count_inferred)

    collected = 0
    critical_collected = 0
    critical_omitted = 0
    missed: list[FactKey] = []
    wrong_value: list[FactKey] = []

    for expected in case.ground_truth:
        found = state_facts.get(expected.key)
        if found is not None and _same_value(expected, found):
            collected += 1
            critical_collected += expected.critical
            continue
        if found is None:
            missed.append(expected.key)
            critical_omitted += expected.critical
        else:
            wrong_value.append(expected.key)

    claims = [fact for fact in state_facts.values() if fact.polarity is not None]
    correct_claims = 0
    unsupported: list[FactKey] = []
    for claim in claims:
        candidates = _ground_truth_for(case, claim.key)
        if any(expected.polarity is claim.polarity for expected in candidates):
            correct_claims += 1
        elif not candidates:
            unsupported.append(claim.key)

    return InformationResult(
        case_id=case.case_id,
        ground_truth_total=len(case.ground_truth),
        collected=collected,
        claims_total=len(claims),
        correct_claims=correct_claims,
        critical_total=len(case.critical_facts),
        critical_collected=critical_collected,
        critical_omitted=critical_omitted,
        missed=tuple(missed),
        wrong_value=tuple(wrong_value),
        unsupported=tuple(unsupported),
    )


def aggregate(results: Iterable[InformationResult]) -> InformationResult:
    """Micro-average: add the counts of every case, then compute the ratios.

    Every fact weighs the same, whatever case it comes from. Per-case values
    remain available on the individual results for a macro-average.
    """
    results = list(results)
    return InformationResult(
        case_id="ALL",
        ground_truth_total=sum(r.ground_truth_total for r in results),
        collected=sum(r.collected for r in results),
        claims_total=sum(r.claims_total for r in results),
        correct_claims=sum(r.correct_claims for r in results),
        critical_total=sum(r.critical_total for r in results),
        critical_collected=sum(r.critical_collected for r in results),
        critical_omitted=sum(r.critical_omitted for r in results),
    )


def _state_facts(
    case: PatientCase, state: PatientState, count_inferred: bool
) -> dict[FactKey, ClinicalFact]:
    """The state's facts, plus inferred ones for ground-truth keys if asked.

    Inferred facts cannot be enumerated (there is one per descendant concept
    in the terminology), so they are only looked up for the keys the ground
    truth asks about.
    """
    facts = state.facts()
    if not count_inferred:
        return facts
    for expected in case.ground_truth:
        if expected.key in facts or expected.key.qualifiers:
            continue
        for fact in state.facts_for(expected.code, expected.temporal_context, infer=True):
            if fact.current.inherited_from is not None:
                facts[fact.key] = fact
    return facts


def _ground_truth_for(case: PatientCase, key: FactKey) -> list[ExpectedFact]:
    """Ground-truth facts a claim can be checked against.

    A qualified claim is checked against the fact with exactly the same key.
    An unqualified claim ("abdominal pain", no site) is vague rather than
    invented: it is checked against every fact of the same concept and
    context, whatever their qualifiers.
    """
    if key.qualifiers:
        return [fact for fact in case.ground_truth if fact.key == key]
    return [
        fact
        for fact in case.ground_truth
        if fact.code == key.code and fact.temporal_context is key.temporal_context
    ]


def _same_value(expected: ExpectedFact, found: ClinicalFact) -> bool:
    if expected.polarity is not None:
        return found.polarity is expected.polarity
    return found.no_data_reason is expected.no_data_reason


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
