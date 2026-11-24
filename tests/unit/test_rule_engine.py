"""Unit tests for rules.engine.rule_engine and the shipped rules.json."""

from datetime import datetime, timedelta
from pathlib import Path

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
    Temporality,
    TemporalContext,
    TimeInterval,
)
from rules.engine.rule_engine import (
    RuleDefinitionError,
    RuleStatus,
    Truth,
    load_rules,
    parse_rules,
)

NOW = datetime(2026, 11, 24, 12, 0)
RULES_FILE = Path(__file__).resolve().parents[2] / "backend/src/rules/rulesets/rules.json"

PAIN = "22253000"
ABDO = "21522001"
RLQ = "301717006"
HEMATEMESIS = "8765009"
MELENA = "2901004"
VOMITING = "422400008"
CHEST = "29857009"
SWEATING = "415690000"
KNEE = "30989003"


class FakeHierarchy:
    PARENTS = {RLQ: [ABDO], ABDO: [PAIN]}

    def ancestors(self, code):
        out, frontier = [], list(self.PARENTS.get(code, []))
        while frontier:
            current = frontier.pop(0)
            out.append(current)
            frontier.extend(self.PARENTS.get(current, []))
        return out


@pytest.fixture
def state():
    hierarchy = FakeHierarchy()
    schema = AttributeSchema(
        {
            ABDO: [
                AttributeConstraint("severity", "number"),
                AttributeConstraint("onset_type", "string"),
            ],
            KNEE: [AttributeConstraint("laterality", "string", identity_bearing=True)],
        },
        hierarchy,
    )
    return PatientState(schema=schema, hierarchy=hierarchy)


def say(state, code, polarity=None, no_data=None, certainty=Certainty.ASSERTED,
        attributes=None, onset_hours_ago=None, verbatim=""):
    temporality = Temporality()
    if onset_hours_ago is not None:
        low, high = onset_hours_ago
        temporality = Temporality(
            onset=TimeInterval(earliest=NOW - timedelta(hours=high),
                               latest=NOW - timedelta(hours=low))
        )
    state.assert_fact(
        Assertion(
            concept=ConceptRef(code=code, system_version="2026-05-01"),
            seq=state.next_seq(),
            polarity=polarity,
            certainty=certainty if polarity else None,
            no_data_reason=no_data,
            temporality=temporality,
            attributes={
                key: AttributeValue(raw=str(value), normalized=value)
                for key, value in (attributes or {}).items()
            },
            provenance=Provenance(turn_index=state.next_seq() + 1, verbatim=verbatim),
        )
    )


def rule(condition, rule_id="R-1", priority=1, category="any", outcome="X"):
    return {
        "id": rule_id,
        "title": f"rule {rule_id}",
        "category": category,
        "priority": priority,
        "outcome": outcome,
        "condition": condition,
        "sources": [{"title": "t", "publisher": "p", "url": "https://example.org"}],
    }


def run(state, *rules, category=None):
    return parse_rules({"rules": list(rules)}).evaluate(state, NOW, category)


def status(state, condition):
    return run(state, rule(condition))[0].status


# ---------------------------------------------------------------------------
# "is present" / "is absent"
# ---------------------------------------------------------------------------

class TestIsCondition:
    def test_present(self, state):
        say(state, ABDO, Polarity.PRESENT)
        assert status(state, {"fact": ABDO, "is": "present"}) is RuleStatus.TRIGGERED

    def test_absent_fact_does_not_trigger_present(self, state):
        say(state, ABDO, Polarity.ABSENT)
        assert status(state, {"fact": ABDO, "is": "present"}) is RuleStatus.NOT_TRIGGERED

    def test_never_mentioned_is_undetermined_not_false(self, state):
        result = run(state, rule({"fact": ABDO, "is": "present"}))[0]
        assert result.status is RuleStatus.UNDETERMINED
        assert result.missing == (ABDO,)

    @pytest.mark.parametrize(
        "reason", [NoDataReason.ASKED_UNKNOWN, NoDataReason.REFUSED, NoDataReason.NOT_ASKED]
    )
    def test_recorded_gap_is_undetermined(self, state, reason):
        say(state, ABDO, no_data=reason)
        assert status(state, {"fact": ABDO, "is": "present"}) is RuleStatus.UNDETERMINED

    def test_is_absent(self, state):
        say(state, ABDO, Polarity.ABSENT)
        assert status(state, {"fact": ABDO, "is": "absent"}) is RuleStatus.TRIGGERED

    def test_is_absent_with_nothing_said_is_undetermined(self, state):
        assert status(state, {"fact": ABDO, "is": "absent"}) is RuleStatus.UNDETERMINED

    def test_hedged_presence_triggers_and_is_flagged(self, state):
        say(state, ABDO, Polarity.PRESENT, certainty=Certainty.HEDGED)
        result = run(state, rule({"fact": ABDO, "is": "present"}))[0]
        assert result.status is RuleStatus.TRIGGERED
        assert result.evidence[0].hedged
        assert "(hedged)" in result.explain()

    def test_absence_inferred_from_a_denied_ancestor(self, state):
        say(state, PAIN, Polarity.ABSENT)
        result = run(state, rule({"fact": RLQ, "is": "present"}))[0]
        assert result.status is RuleStatus.NOT_TRIGGERED

    def test_past_history_is_separate_from_the_current_episode(self, state):
        say(state, ABDO, Polarity.PRESENT)
        condition = {"fact": ABDO, "is": "present", "context": "past_history"}
        assert status(state, condition) is RuleStatus.UNDETERMINED


class TestQualifiers:
    def say_knee(self, state, side, polarity):
        state.assert_fact(
            Assertion(
                concept=ConceptRef(code=KNEE, system_version="2026-05-01"),
                seq=state.next_seq(),
                polarity=polarity,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw=side, normalized=side)},
            )
        )

    def test_qualified_condition_targets_one_variant(self, state):
        self.say_knee(state, "left", Polarity.PRESENT)
        self.say_knee(state, "right", Polarity.ABSENT)
        left = {"fact": KNEE, "is": "present", "qualifiers": {"laterality": "left"}}
        right = {"fact": KNEE, "is": "present", "qualifiers": {"laterality": "right"}}
        assert status(state, left) is RuleStatus.TRIGGERED
        assert status(state, right) is RuleStatus.NOT_TRIGGERED

    def test_unqualified_condition_triggers_on_any_variant(self, state):
        self.say_knee(state, "right", Polarity.PRESENT)
        assert status(state, {"fact": KNEE, "is": "present"}) is RuleStatus.TRIGGERED

    def test_one_side_denied_and_the_other_unknown_is_undetermined(self, state):
        self.say_knee(state, "right", Polarity.ABSENT)
        state.assert_fact(
            Assertion(concept=ConceptRef(code=KNEE, system_version="2026-05-01"),
                      seq=state.next_seq(), no_data_reason=NoDataReason.ASKED_UNKNOWN)
        )
        assert status(state, {"fact": KNEE, "is": "present"}) is RuleStatus.UNDETERMINED


# ---------------------------------------------------------------------------
# Attributes and durations
# ---------------------------------------------------------------------------

class TestAttributeCondition:
    SEVERE = {"fact": ABDO, "attribute": "severity", "op": ">=", "value": 7}

    def test_threshold_met(self, state):
        say(state, ABDO, Polarity.PRESENT, attributes={"severity": 8})
        assert status(state, self.SEVERE) is RuleStatus.TRIGGERED

    def test_threshold_not_met(self, state):
        say(state, ABDO, Polarity.PRESENT, attributes={"severity": 4})
        assert status(state, self.SEVERE) is RuleStatus.NOT_TRIGGERED

    def test_attribute_not_given_is_undetermined(self, state):
        say(state, ABDO, Polarity.PRESENT)
        result = run(state, rule(self.SEVERE))[0]
        assert result.status is RuleStatus.UNDETERMINED

    def test_symptom_absent_is_not_triggered(self, state):
        say(state, ABDO, Polarity.ABSENT)
        assert status(state, self.SEVERE) is RuleStatus.NOT_TRIGGERED

    def test_type_mismatch_is_undetermined_not_a_crash(self, state):
        say(state, ABDO, Polarity.PRESENT, attributes={"severity": "a lot"})
        assert status(state, self.SEVERE) is RuleStatus.UNDETERMINED

    def test_string_equality(self, state):
        say(state, ABDO, Polarity.PRESENT, attributes={"onset_type": "sudden"})
        condition = {"fact": ABDO, "attribute": "onset_type", "op": "==", "value": "sudden"}
        assert status(state, condition) is RuleStatus.TRIGGERED


class TestDurationCondition:
    THREE_DAYS = {"fact": VOMITING, "duration_hours": {"op": ">=", "value": 72}}

    def test_long_enough_even_at_the_shortest(self, state):
        say(state, VOMITING, Polarity.PRESENT, onset_hours_ago=(80, 96))
        assert status(state, self.THREE_DAYS) is RuleStatus.TRIGGERED

    def test_too_short_even_at_the_longest(self, state):
        say(state, VOMITING, Polarity.PRESENT, onset_hours_ago=(10, 24))
        assert status(state, self.THREE_DAYS) is RuleStatus.NOT_TRIGGERED

    def test_interval_straddling_the_threshold_is_undetermined(self, state):
        """'Two or three days': could be under or over 72 hours."""
        say(state, VOMITING, Polarity.PRESENT, onset_hours_ago=(48, 80))
        assert status(state, self.THREE_DAYS) is RuleStatus.UNDETERMINED

    def test_no_onset_given_is_undetermined(self, state):
        say(state, VOMITING, Polarity.PRESENT)
        assert status(state, self.THREE_DAYS) is RuleStatus.UNDETERMINED

    def test_below_threshold_operator(self, state):
        say(state, VOMITING, Polarity.PRESENT, onset_hours_ago=(1, 2))
        condition = {"fact": VOMITING, "duration_hours": {"op": "<", "value": 24}}
        assert status(state, condition) is RuleStatus.TRIGGERED


# ---------------------------------------------------------------------------
# all / any with three-valued logic
# ---------------------------------------------------------------------------

class TestCombinators:
    BLEEDING = {
        "all": [
            {"fact": ABDO, "is": "present"},
            {"any": [{"fact": HEMATEMESIS, "is": "present"},
                     {"fact": MELENA, "is": "present"}]},
        ]
    }

    def test_all_true(self, state):
        say(state, ABDO, Polarity.PRESENT)
        say(state, MELENA, Polarity.PRESENT)
        assert status(state, self.BLEEDING) is RuleStatus.TRIGGERED

    def test_one_false_part_settles_all(self, state):
        """No abdominal pain: no need to ask about bleeding for this rule."""
        say(state, ABDO, Polarity.ABSENT)
        assert status(state, self.BLEEDING) is RuleStatus.NOT_TRIGGERED

    def test_any_with_one_true_part_ignores_unknowns(self, state):
        say(state, ABDO, Polarity.PRESENT)
        say(state, HEMATEMESIS, Polarity.PRESENT)
        assert status(state, self.BLEEDING) is RuleStatus.TRIGGERED

    def test_any_with_all_parts_false(self, state):
        say(state, ABDO, Polarity.PRESENT)
        say(state, HEMATEMESIS, Polarity.ABSENT)
        say(state, MELENA, Polarity.ABSENT)
        assert status(state, self.BLEEDING) is RuleStatus.NOT_TRIGGERED

    def test_missing_lists_what_would_settle_the_rule(self, state):
        say(state, ABDO, Polarity.PRESENT)
        say(state, HEMATEMESIS, Polarity.ABSENT)
        result = run(state, rule(self.BLEEDING))[0]
        assert result.status is RuleStatus.UNDETERMINED
        assert result.missing == (MELENA,)

    def test_evidence_gathers_every_true_part(self, state):
        say(state, ABDO, Polarity.PRESENT, verbatim="j'ai mal au ventre")
        say(state, MELENA, Polarity.PRESENT, verbatim="selles noires")
        result = run(state, rule(self.BLEEDING))[0]
        assert {e.code for e in result.evidence} == {ABDO, MELENA}
        assert '"selles noires"' in result.explain()


# ---------------------------------------------------------------------------
# Rule sets
# ---------------------------------------------------------------------------

class TestRuleSet:
    def test_ordering(self, state):
        say(state, ABDO, Polarity.PRESENT)
        results = run(
            state,
            rule({"fact": ABDO, "is": "present"}, "LOW", priority=1),
            rule({"fact": ABDO, "is": "present"}, "HIGH", priority=3),
            rule({"fact": CHEST, "is": "present"}, "UNDET", priority=5),
            rule({"fact": ABDO, "is": "absent"}, "NO", priority=9),
        )
        assert [r.rule.id for r in results] == ["HIGH", "LOW", "UNDET", "NO"]

    def test_category_filter_keeps_any(self, state):
        rules = (
            rule({"fact": ABDO, "is": "present"}, "A", category="abdominal_pain"),
            rule({"fact": ABDO, "is": "present"}, "C", category="chest_pain"),
            rule({"fact": ABDO, "is": "present"}, "G", category="any"),
        )
        ids = {r.rule.id for r in run(state, *rules, category="abdominal_pain")}
        assert ids == {"A", "G"}

    def test_no_category_evaluates_everything(self, state):
        rules = (
            rule({"fact": ABDO, "is": "present"}, "A", category="abdominal_pain"),
            rule({"fact": ABDO, "is": "present"}, "C", category="chest_pain"),
        )
        assert len(run(state, *rules)) == 2

    def test_explain_not_triggered(self, state):
        say(state, ABDO, Polarity.ABSENT)
        result = run(state, rule({"fact": ABDO, "is": "present"}))[0]
        assert result.explain() == "R-1 not triggered."


class TestRuleDefinitionErrors:
    def reject(self, raw, match):
        with pytest.raises(RuleDefinitionError, match=match):
            parse_rules({"rules": [raw]})

    def test_missing_source(self):
        raw = rule({"fact": ABDO, "is": "present"})
        raw["sources"] = []
        self.reject(raw, "at least one source")

    def test_missing_field(self):
        raw = rule({"fact": ABDO, "is": "present"})
        del raw["outcome"]
        self.reject(raw, "missing 'outcome'")

    def test_non_integer_priority(self):
        raw = rule({"fact": ABDO, "is": "present"})
        raw["priority"] = "high"
        self.reject(raw, "integer")

    def test_unknown_review_status(self):
        raw = rule({"fact": ABDO, "is": "present"})
        raw["review_status"] = "APPROVED_BY_LLM"
        self.reject(raw, "review_status")

    def test_non_snomed_fact(self):
        self.reject(rule({"fact": "abdominal_pain", "is": "present"}), "SNOMED")

    def test_unknown_operator(self):
        condition = {"fact": ABDO, "attribute": "severity", "op": "~", "value": 1}
        self.reject(rule(condition), "operator")

    def test_bad_is_value(self):
        self.reject(rule({"fact": ABDO, "is": "unknown"}), "'is'")

    def test_unreadable_condition(self):
        self.reject(rule({"fact": ABDO}), "cannot tell")

    def test_empty_all(self):
        self.reject(rule({"all": []}), "non-empty")

    def test_duplicate_ids(self):
        with pytest.raises(RuleDefinitionError, match="duplicate"):
            parse_rules({"rules": [rule({"fact": ABDO, "is": "present"})] * 2})


# ---------------------------------------------------------------------------
# The shipped rules.json
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ruleset():
    return load_rules(RULES_FILE)


class TestShippedRules:
    def test_file_loads(self, ruleset):
        assert len(ruleset.rules) >= 10

    def test_no_rule_claims_to_be_reviewed(self, ruleset):
        """Until a clinician signs off, every rule stays UNREVIEWED."""
        assert {r.review_status for r in ruleset.rules} == {"UNREVIEWED"}

    def test_every_rule_cites_a_source_with_a_url(self, ruleset):
        for r in ruleset.rules:
            assert r.sources and all(s.url.startswith("https://") for s in r.sources), r.id

    def test_outcomes_are_known_orientation_levels(self, ruleset):
        assert {r.outcome for r in ruleset.rules} <= {
            "EMERGENCY_EVALUATION", "RAPID_MEDICAL_ASSESSMENT"
        }

    def test_chest_pain_with_sweating(self, ruleset, state):
        say(state, CHEST, Polarity.PRESENT)
        say(state, SWEATING, Polarity.PRESENT)
        triggered = [
            r.rule.id for r in ruleset.evaluate(state, NOW, "chest_pain")
            if r.status is RuleStatus.TRIGGERED
        ]
        assert "CHEST-002" in triggered

    def test_quiet_abdominal_case_triggers_nothing(self, ruleset, state):
        say(state, ABDO, Polarity.PRESENT, attributes={"severity": 3, "onset_type": "gradual"})
        say(state, HEMATEMESIS, Polarity.ABSENT)
        say(state, MELENA, Polarity.ABSENT)
        say(state, VOMITING, Polarity.ABSENT)
        results = {r.rule.id: r for r in ruleset.evaluate(state, NOW, "abdominal_pain")}
        assert not [r for r in results.values() if r.status is RuleStatus.TRIGGERED]
        assert results["ABD-001"].status is RuleStatus.NOT_TRIGGERED
        # FEVER-001 applies to every category; fever was never asked about.
        assert results["FEVER-001"].status is RuleStatus.UNDETERMINED

    def test_truth_enum_is_exported(self):
        assert {t.value for t in Truth} == {"true", "false", "unknown"}
