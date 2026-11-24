"""Unit tests for evaluation.metrics.efficiency_metrics."""

import pytest

from core.models.patient_state import AskedQuestion, PatientState
from evaluation.metrics.efficiency_metrics import (
    EfficiencyResult,
    evaluate_efficiency,
    number_of_questions,
    summarize,
)
from evaluation.metrics.information_metrics import InformationResult


def information(collected, total, case_id="ABD_001"):
    return InformationResult(
        case_id=case_id,
        ground_truth_total=total,
        collected=collected,
        claims_total=0,
        correct_claims=0,
        critical_total=0,
        critical_collected=0,
        critical_omitted=0,
    )


def state_with_questions(count):
    state = PatientState()
    for turn in range(count):
        state.record_question(AskedQuestion(f"10000000{turn}", turn, "?"))
    return state


class TestPerInterview:
    def test_number_of_questions_reads_the_question_log(self):
        assert number_of_questions(state_with_questions(4)) == 4

    def test_attribute_follow_ups_count_as_questions(self):
        state = state_with_questions(1)
        state.record_question(AskedQuestion("100000000", 1, "From 0 to 10?", "severity"))
        assert number_of_questions(state) == 2

    def test_efficiency(self):
        result = evaluate_efficiency(state_with_questions(4), information(3, 6))
        assert result.questions == 4
        assert result.recall == 0.5
        assert result.question_efficiency == pytest.approx(0.125)

    def test_no_question_means_no_efficiency(self):
        result = evaluate_efficiency(state_with_questions(0), information(1, 2))
        assert result.question_efficiency is None

    def test_undefined_recall_means_no_efficiency(self):
        result = EfficiencyResult("ABD_001", questions=3, recall=None)
        assert result.question_efficiency is None

    def test_fewer_questions_for_the_same_recall_is_more_efficient(self):
        long = evaluate_efficiency(state_with_questions(10), information(4, 5))
        short = evaluate_efficiency(state_with_questions(5), information(4, 5))
        assert short.question_efficiency > long.question_efficiency


class TestSummary:
    def test_averages(self):
        summary = summarize(
            [
                EfficiencyResult("A", questions=4, recall=0.8),   # 0.2
                EfficiencyResult("B", questions=10, recall=1.0),  # 0.1
            ]
        )
        assert summary.cases == 2
        assert summary.average_questions == 7
        assert summary.mean_question_efficiency == pytest.approx(0.15)
        assert summary.cases_without_questions == 0

    def test_interviews_without_questions_are_counted_apart(self):
        summary = summarize(
            [
                EfficiencyResult("A", questions=0, recall=0.5),
                EfficiencyResult("B", questions=5, recall=0.5),
            ]
        )
        assert summary.average_questions == 2.5
        assert summary.mean_question_efficiency == pytest.approx(0.1)
        assert summary.cases_without_questions == 1

    def test_empty(self):
        summary = summarize([])
        assert summary.cases == 0
        assert summary.average_questions is None
        assert summary.mean_question_efficiency is None
