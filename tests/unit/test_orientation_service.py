"""Unit tests for orientation.orientation_service."""

from datetime import datetime
from pathlib import Path

import pytest

from core.models.patient_state import (
    Assertion,
    Certainty,
    ConceptRef,
    PatientState,
    Polarity,
    Provenance,
)
from orientation.orientation_service import (
    OrientationLevel,
    UnknownOutcomeError,
    assess,
    orient,
)
from rules.engine.rule_engine import load_rules, parse_rules

NOW = datetime(2026, 11, 24, 12, 0)
RULES_FILE = Path(__file__).resolve().parents[2] / "backend/src/rules/rulesets/rules.json"

A, B, C = "100000001", "100000002", "100000003"
EMERGENCY = "EMERGENCY_EVALUATION"
RAPID = "RAPID_MEDICAL_ASSESSMENT"


def rule(rule_id, code, outcome, priority=None):
    return {
        "id": rule_id,
        "title": rule_id,
        "category": "any",
        "priority": priority if priority is not None else (3 if outcome == EMERGENCY else 2),
        "outcome": outcome,
        "condition": {"fact": code, "is": "present"},
        "sources": [{"title": "t", "publisher": "p", "url": "https://example.org"}],
    }


RULES = parse_rules(
    {
        "rules": [
            rule("EMERG-A", A, EMERGENCY),
            rule("RAPID-B", B, RAPID),
            rule("EMERG-C", C, EMERGENCY),
        ]
    }
)


def say(state, code, polarity, certainty=Certainty.ASSERTED):
    state.assert_fact(
        Assertion(
            concept=ConceptRef(code=code, system_version="2026-05-01"),
            seq=state.next_seq(),
            polarity=polarity,
            certainty=certainty,
            provenance=Provenance(turn_index=state.next_seq() + 1),
        )
    )


@pytest.fixture
def state():
    return PatientState()


def answered(state, present=(), absent=()):
    for code in present:
        say(state, code, Polarity.PRESENT)
    for code in absent:
        say(state, code, Polarity.ABSENT)
    return assess(state, RULES, NOW)


class TestLevels:
    def test_everything_answered_and_clear(self, state):
        result = answered(state, absent=(A, B, C))
        assert result.level is OrientationLevel.STANDARD_CONSULTATION
        assert result.is_final

    def test_nothing_answered_is_insufficient_not_standard(self, state):
        result = answered(state)
        assert result.level is OrientationLevel.INSUFFICIENT_INFORMATION
        assert not result.is_final

    def test_rapid_rule_triggered(self, state):
        result = answered(state, present=(B,), absent=(A, C))
        assert result.level is OrientationLevel.RAPID_MEDICAL_ASSESSMENT
        assert result.is_final

    def test_emergency_wins_over_rapid(self, state):
        result = answered(state, present=(A, B), absent=(C,))
        assert result.level is OrientationLevel.EMERGENCY_EVALUATION

    def test_emergency_decides_even_with_open_questions(self, state):
        result = answered(state, present=(A,))
        assert result.level is OrientationLevel.EMERGENCY_EVALUATION
        assert result.is_final, "nothing more urgent than an emergency is left"


class TestCouldEscalate:
    def test_rapid_with_an_open_emergency_rule_is_not_final(self, state):
        result = answered(state, present=(B,), absent=(A,))
        assert result.level is OrientationLevel.RAPID_MEDICAL_ASSESSMENT
        assert not result.is_final
        assert [r.rule.id for r in result.could_escalate] == ["EMERG-C"]
        assert result.missing_concepts == (C,)

    def test_insufficient_lists_every_open_rule_most_urgent_first(self, state):
        result = answered(state)
        assert [r.rule.id for r in result.could_escalate] == [
            "EMERG-A", "EMERG-C", "RAPID-B"
        ]
        assert result.missing_concepts == (A, C, B)

    def test_answering_the_missing_concept_settles_it(self, state):
        result = answered(state, present=(B,), absent=(A,))
        say(state, C, Polarity.ABSENT)
        settled = assess(state, RULES, NOW)
        assert settled.is_final
        assert settled.level is result.level


class TestExplanation:
    def test_standard_explanation(self, state):
        lines = answered(state, absent=(A, B, C)).explanation()
        assert lines[0] == "Orientation: STANDARD_CONSULTATION"
        assert "No rule triggered" in lines[1]

    def test_triggered_and_open_rules_are_both_explained(self, state):
        lines = answered(state, present=(B,), absent=(A,)).explanation()
        assert any("RAPID-B triggered" in line for line in lines)
        assert any(line.startswith("Could escalate: EMERG-C") for line in lines)

    def test_hedged_evidence_is_flagged(self, state):
        say(state, A, Polarity.PRESENT, certainty=Certainty.HEDGED)
        lines = assess(state, RULES, NOW).explanation()
        assert any("hedged or inferred" in line for line in lines)


class TestConfiguration:
    def test_unknown_outcome_is_refused(self, state):
        bad = parse_rules({"rules": [rule("X", A, "CALL_A_FRIEND")]})
        say(state, A, Polarity.PRESENT)
        with pytest.raises(UnknownOutcomeError, match="CALL_A_FRIEND"):
            assess(state, bad, NOW)

    def test_no_rules_at_all(self):
        assert orient([]).level is OrientationLevel.STANDARD_CONSULTATION

    def test_shipped_rules_use_known_outcomes(self, state):
        assess(state, load_rules(RULES_FILE), NOW)  # must not raise
