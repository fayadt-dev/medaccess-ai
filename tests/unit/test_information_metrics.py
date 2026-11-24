"""Unit tests for evaluation.metrics.information_metrics."""

import pytest

from core.models.patient_state import (
    Assertion,
    AttributeConstraint,
    AttributeSchema,
    AttributeValue,
    Certainty,
    ConceptRef,
    NoDataReason,
    PatientState,
    Polarity,
    Provenance,
    TemporalContext,
)
from evaluation.cases import parse_case
from evaluation.metrics.information_metrics import aggregate, evaluate_case

ABDO = "21522001"
VOMITING = "422400008"
FEVER = "386661006"
DIARRHEA = "62315008"
ALLERGY = "91936005"
RLQ = "301717006"


class FakeHierarchy:
    PARENTS = {RLQ: [ABDO]}

    def ancestors(self, code):
        return self.PARENTS.get(code, [])


def make_case(facts, case_id="ABD_001"):
    return parse_case(
        {
            "schema_version": "1.0.0",
            "case_id": case_id,
            "category": "abdominal_pain",
            "terminology": {"system": "http://snomed.info/sct", "version": "2026-05-01"},
            "initial_statement": "I have a stomach ache.",
            "ground_truth": facts,
        }
    )


@pytest.fixture
def case():
    return make_case(
        [
            {"code": ABDO, "qualifiers": {"site": "rlq"}, "polarity": "PRESENT",
             "critical": True},
            {"code": VOMITING, "polarity": "PRESENT"},
            {"code": FEVER, "polarity": "PRESENT", "critical": True},
            {"code": DIARRHEA, "polarity": "ABSENT"},
            {"code": ALLERGY, "temporal_context": "past_history",
             "no_data_reason": "ASKED_UNKNOWN"},
        ]
    )


@pytest.fixture
def state():
    hierarchy = FakeHierarchy()
    schema = AttributeSchema(
        {ABDO: [AttributeConstraint("site", "string", identity_bearing=True)]},
        hierarchy,
    )
    return PatientState(schema=schema, hierarchy=hierarchy)


def say(state, code, polarity=None, no_data=None, site=None,
        context=TemporalContext.CURRENT_EPISODE, certainty=Certainty.ASSERTED):
    state.assert_fact(
        Assertion(
            concept=ConceptRef(code=code, system_version="2026-05-01"),
            seq=state.next_seq(),
            polarity=polarity,
            certainty=certainty if polarity else None,
            no_data_reason=no_data,
            temporal_context=context,
            attributes={"site": AttributeValue(raw=site, normalized=site)} if site else {},
            provenance=Provenance(turn_index=state.next_seq()),
        )
    )


def perfect(state):
    say(state, ABDO, Polarity.PRESENT, site="rlq")
    say(state, VOMITING, Polarity.PRESENT)
    say(state, FEVER, Polarity.PRESENT)
    say(state, DIARRHEA, Polarity.ABSENT)
    say(state, ALLERGY, no_data=NoDataReason.ASKED_UNKNOWN,
        context=TemporalContext.PAST_HISTORY)


class TestPerfectInterview:
    def test_all_metrics_are_one(self, case, state):
        perfect(state)
        result = evaluate_case(case, state)
        assert result.recall == 1.0
        assert result.precision == 1.0
        assert result.f1 == 1.0
        assert result.critical_recall == 1.0
        assert result.critical_omission_rate == 0.0
        assert not result.missed and not result.wrong_value and not result.unsupported


class TestEmptyInterview:
    def test_nothing_collected(self, case, state):
        result = evaluate_case(case, state)
        assert result.recall == 0.0
        assert result.critical_recall == 0.0
        assert result.critical_omission_rate == 1.0
        assert len(result.missed) == 5

    def test_precision_is_undefined_without_claims(self, case, state):
        result = evaluate_case(case, state)
        assert result.precision is None
        assert result.f1 is None


class TestRecall:
    def test_partial_recall(self, case, state):
        say(state, VOMITING, Polarity.PRESENT)
        say(state, DIARRHEA, Polarity.ABSENT)
        assert evaluate_case(case, state).recall == pytest.approx(2 / 5)

    def test_wrong_polarity_is_not_collected(self, case, state):
        say(state, DIARRHEA, Polarity.PRESENT)
        result = evaluate_case(case, state)
        assert result.collected == 0
        assert [k.code for k in result.wrong_value] == [DIARRHEA]

    def test_missing_qualifier_is_not_collected(self, case, state):
        """'Abdominal pain' without the site does not collect 'RLQ pain'."""
        say(state, ABDO, Polarity.PRESENT)
        result = evaluate_case(case, state)
        assert result.collected == 0
        assert ABDO in [k.code for k in result.missed]
        assert result.unsupported == (), "a vague claim is not an invented one"

    def test_wrong_qualifier_is_not_collected(self, case, state):
        say(state, ABDO, Polarity.PRESENT, site="epigastric")
        assert evaluate_case(case, state).collected == 0

    def test_wrong_temporal_context_is_not_collected(self, case, state):
        say(state, ALLERGY, no_data=NoDataReason.ASKED_UNKNOWN)
        assert evaluate_case(case, state).collected == 0

    def test_no_data_reason_must_match(self, case, state):
        say(state, ALLERGY, no_data=NoDataReason.REFUSED,
            context=TemporalContext.PAST_HISTORY)
        result = evaluate_case(case, state)
        assert result.collected == 0
        assert len(result.wrong_value) == 1

    def test_certainty_is_not_part_of_recall(self, case, state):
        say(state, VOMITING, Polarity.PRESENT, certainty=Certainty.HEDGED)
        assert evaluate_case(case, state).collected == 1

    def test_the_latest_answer_is_the_one_evaluated(self, case, state):
        say(state, DIARRHEA, Polarity.PRESENT)
        say(state, DIARRHEA, Polarity.ABSENT)
        assert evaluate_case(case, state).collected == 1


class TestPrecision:
    def test_unsupported_claim_lowers_precision(self, case, state):
        say(state, VOMITING, Polarity.PRESENT)
        say(state, "271807003", Polarity.PRESENT)  # rash, not in ground truth
        result = evaluate_case(case, state)
        assert result.precision == 0.5
        assert [k.code for k in result.unsupported] == ["271807003"]

    def test_wrong_value_claim_lowers_precision_but_is_not_unsupported(
        self, case, state
    ):
        say(state, DIARRHEA, Polarity.PRESENT)
        result = evaluate_case(case, state)
        assert result.precision == 0.0
        assert result.unsupported == ()

    def test_recorded_gaps_are_not_claims(self, case, state):
        say(state, VOMITING, Polarity.PRESENT)
        say(state, "271807003", no_data=NoDataReason.NOT_ASKED)
        result = evaluate_case(case, state)
        assert result.claims_total == 1
        assert result.precision == 1.0


class TestCriticalFacts:
    def test_critical_recall(self, case, state):
        say(state, FEVER, Polarity.PRESENT)
        assert evaluate_case(case, state).critical_recall == 0.5

    def test_wrong_value_is_not_an_omission(self, case, state):
        """The question was asked; the answer was recorded wrongly."""
        say(state, FEVER, Polarity.ABSENT)
        say(state, ABDO, Polarity.ABSENT, site="rlq")
        result = evaluate_case(case, state)
        assert result.critical_recall == 0.0
        assert result.critical_omission_rate == 0.0

    def test_a_case_without_critical_facts(self, state):
        case = make_case([{"code": VOMITING, "polarity": "PRESENT"}])
        result = evaluate_case(case, state)
        assert result.critical_recall is None
        assert result.critical_omission_rate is None


class TestInferredFacts:
    @pytest.fixture
    def rlq_case(self):
        return make_case([{"code": RLQ, "polarity": "ABSENT"}])

    def test_inferred_absence_is_ignored_by_default(self, rlq_case, state):
        say(state, ABDO, Polarity.ABSENT)
        assert evaluate_case(rlq_case, state).collected == 0

    def test_inferred_absence_counts_when_asked(self, rlq_case, state):
        say(state, ABDO, Polarity.ABSENT)
        assert evaluate_case(rlq_case, state, count_inferred=True).collected == 1

    def test_counting_inferred_facts_does_not_add_claims(self, rlq_case, state):
        """Inferred facts are looked up for ground-truth keys only."""
        say(state, ABDO, Polarity.ABSENT)
        plain = evaluate_case(rlq_case, state)
        inferred = evaluate_case(rlq_case, state, count_inferred=True)
        assert inferred.claims_total == plain.claims_total + 1
        assert inferred.unsupported == plain.unsupported


class TestAggregate:
    def test_micro_average_weighs_every_fact_equally(self, case, state):
        say(state, VOMITING, Polarity.PRESENT)
        first = evaluate_case(case, state)                     # 1 of 5
        small = make_case([{"code": VOMITING, "polarity": "PRESENT"}], "ABD_002")
        second = evaluate_case(small, state)                   # 1 of 1
        total = aggregate([first, second])
        assert total.recall == pytest.approx(2 / 6)
        assert total.case_id == "ALL"

    def test_aggregate_of_nothing(self):
        total = aggregate([])
        assert total.recall is None
        assert total.precision is None


class TestVagueClaims:
    def test_vague_true_claim_counts_as_correct(self, case, state):
        say(state, ABDO, Polarity.PRESENT)
        result = evaluate_case(case, state)
        assert result.precision == 1.0
        assert result.recall == 0.0, "the site is still missing"

    def test_vague_claim_with_the_wrong_polarity_is_wrong(self, case, state):
        say(state, ABDO, Polarity.ABSENT)
        result = evaluate_case(case, state)
        assert result.precision == 0.0
        assert result.unsupported == ()

    def test_qualified_claim_at_a_site_absent_from_the_truth_is_unsupported(
        self, case, state
    ):
        say(state, ABDO, Polarity.PRESENT, site="epigastric")
        result = evaluate_case(case, state)
        assert result.precision == 0.0
        assert len(result.unsupported) == 1
