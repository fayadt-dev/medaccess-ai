"""
Interview efficiency metrics.

Measure how much interaction is needed to collect the information.

- number_of_questions: questions recorded in the PatientState question log
  (`state.questions`). A follow-up about one attribute ("how bad, from 0 to
  10?") counts as a question like any other.
- question_efficiency = recall / number_of_questions, as defined in the
  README. Preliminary: it may become weighted later.

An interview with no question has no efficiency (None) rather than an
infinite one, and is reported separately so it does not distort averages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from core.models.patient_state import PatientState
from evaluation.metrics.information_metrics import InformationResult


@dataclass(frozen=True)
class EfficiencyResult:
    case_id: str
    questions: int
    recall: float | None

    @property
    def question_efficiency(self) -> float | None:
        if self.recall is None or self.questions == 0:
            return None
        return self.recall / self.questions


@dataclass(frozen=True)
class EfficiencySummary:
    cases: int
    average_questions: float | None
    mean_question_efficiency: float | None
    cases_without_questions: int


def number_of_questions(state: PatientState) -> int:
    return len(state.questions)


def evaluate_efficiency(state: PatientState, information: InformationResult) -> EfficiencyResult:
    """Efficiency of one interview, given its information result."""
    return EfficiencyResult(
        case_id=information.case_id,
        questions=number_of_questions(state),
        recall=information.recall,
    )


def summarize(results: Iterable[EfficiencyResult]) -> EfficiencySummary:
    """Average over cases.

    The mean efficiency is a macro-average over the cases where it is defined:
    each interview counts once, whatever its length.
    """
    results = list(results)
    efficiencies = [
        r.question_efficiency for r in results if r.question_efficiency is not None
    ]
    return EfficiencySummary(
        cases=len(results),
        average_questions=(
            sum(r.questions for r in results) / len(results) if results else None
        ),
        mean_question_efficiency=(
            sum(efficiencies) / len(efficiencies) if efficiencies else None
        ),
        cases_without_questions=sum(1 for r in results if r.questions == 0),
    )
