"""Unit tests for core.models.patient_state."""

from datetime import datetime, timedelta

import pytest

from core.models.patient_state import (
    SCHEMA_VERSION,
    AmbiguousFactError,
    AskedQuestion,
    Assertion,
    AttributeConstraint,
    AttributeSchema,
    AttributeValue,
    Certainty,
    ConceptRef,
    Course,
    ExtractionConfidence,
    Informant,
    NoDataReason,
    Origin,
    PatientState,
    Polarity,
    Provenance,
    Reliability,
    Temporality,
    TemporalContext,
    TimeInterval,
    FactKey,
    migrate,
    infer_absence,
    resolve,
)

# Codes are used as opaque identifiers. The hierarchy between them is faked by
# FakeHierarchy below and is not meant to reproduce SNOMED's real one.
SV = "2026-05-01"

ABDO = "21522001"      # abdominal pain
RLQ = "301717006"      # right lower quadrant pain
EPIGASTRIC = "79922009"  # epigastric pain
FEVER = "386661006"    # fever
KNEE = "30989003"      # knee pain
PAIN = "22253000"      # pain, the shared ancestor


class FakeHierarchy:
    """Ancestor closure, nearest first. Counts its calls so the tests can show
    that inference stays bounded however broad the denial is."""

    PARENTS = {RLQ: [ABDO], EPIGASTRIC: [ABDO], ABDO: [PAIN], KNEE: [PAIN]}

    def __init__(self):
        self.calls = 0

    def ancestors(self, code):
        self.calls += 1
        out, frontier, seen = [], list(self.PARENTS.get(code, [])), {code}
        while frontier:                      # breadth-first: nearest first
            current = frontier.pop(0)
            if current in seen:
                continue
            seen.add(current)
            out.append(current)
            frontier.extend(self.PARENTS.get(current, []))
        return out


@pytest.fixture
def hierarchy():
    return FakeHierarchy()


@pytest.fixture
def schema(hierarchy):
    return AttributeSchema(
        {
            ABDO: [
                AttributeConstraint("severity", "number", allowed_units=("nrs_0_10",)),
                AttributeConstraint(
                    "site", "string", allowed_values=("rlq", "epigastric"),
                    identity_bearing=True,
                ),
            ],
            RLQ: [AttributeConstraint("rebound", "bool")],
            KNEE: [
                AttributeConstraint(
                    "laterality", "string", allowed_values=("left", "right"),
                    identity_bearing=True,
                )
            ],
            FEVER: [
                AttributeConstraint("temperature", "number", allowed_units=("Cel",))
            ],
        },
        hierarchy,
    )


@pytest.fixture
def state(schema, hierarchy):
    return PatientState(schema=schema, hierarchy=hierarchy)


def concept(code=ABDO, version=SV):
    return ConceptRef(code=code, system_version=version)


def present(state, code=ABDO, turn=1, certainty=Certainty.ASSERTED, **kw):
    return Assertion(
        concept=concept(code), seq=state.next_seq(), polarity=Polarity.PRESENT,
        certainty=certainty, provenance=Provenance(turn_index=turn), **kw
    )


def absent(state, code=ABDO, turn=1, **kw):
    return Assertion(
        concept=concept(code), seq=state.next_seq(), polarity=Polarity.ABSENT,
        certainty=Certainty.ASSERTED, provenance=Provenance(turn_index=turn), **kw
    )


# ---------------------------------------------------------------------------
# Core invariant: UNKNOWN != NEGATIVE, enforced by construction
# ---------------------------------------------------------------------------

class TestInvariant:
    def test_polarity_and_no_data_together_is_rejected(self):
        with pytest.raises(ValueError, match="either a polarity or a no_data_reason"):
            Assertion(
                concept=concept(), seq=0, polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED, no_data_reason=NoDataReason.NOT_ASKED,
            )

    def test_neither_polarity_nor_no_data_is_rejected(self):
        with pytest.raises(ValueError, match="either a polarity or a no_data_reason"):
            Assertion(concept=concept(), seq=0)

    def test_polarity_without_certainty_is_rejected(self):
        with pytest.raises(ValueError, match="certainty is required"):
            Assertion(concept=concept(), seq=0, polarity=Polarity.PRESENT)

    def test_no_data_assertion_cannot_carry_attributes(self):
        with pytest.raises(ValueError, match="cannot carry attributes"):
            Assertion(
                concept=concept(), seq=0, no_data_reason=NoDataReason.ASKED_UNKNOWN,
                attributes={"severity": AttributeValue(raw="7", normalized=7.0)},
            )

    def test_inherited_must_name_its_source(self):
        with pytest.raises(ValueError, match="inherited assertions must record"):
            Assertion(
                concept=concept(), seq=0, polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED, origin=Origin.INHERITED,
            )

    def test_never_asserted_is_not_absent(self, state):
        assert state.status_of(FEVER) is None
        state.assert_fact(present(state, ABDO))
        assert state.status_of(FEVER) is None, "silence must never read as ABSENT"


class TestConceptRef:
    def test_version_is_mandatory(self):
        with pytest.raises(ValueError, match="system_version is required"):
            ConceptRef(code=ABDO)

    def test_code_is_mandatory(self):
        with pytest.raises(ValueError, match="code is required"):
            ConceptRef(code="", system_version=SV)


# ---------------------------------------------------------------------------
# Resolution and revisions
# ---------------------------------------------------------------------------

class TestResolution:
    def test_last_direct_assertion_wins(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        state.assert_fact(absent(state, ABDO, turn=9))
        assert state.status_of(ABDO).polarity is Polarity.ABSENT

    def test_history_is_preserved(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        state.assert_fact(absent(state, ABDO, turn=9))
        assert len(state.status_of(ABDO).history) == 2

    def test_revision_is_detected_and_spanned(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        state.assert_fact(absent(state, ABDO, turn=9))
        fact = state.status_of(ABDO)
        assert fact.has_revisions()
        assert fact.revision_span() == (2, 9)

    def test_revision_span_brackets_the_flip_not_the_first_mention(self, state):
        state.assert_fact(present(state, ABDO, turn=1))
        state.assert_fact(present(state, ABDO, turn=5))
        state.assert_fact(absent(state, ABDO, turn=9))
        assert state.status_of(ABDO).revision_span() == (5, 9)

    def test_revision_span_reports_the_most_recent_flip(self, state):
        state.assert_fact(present(state, ABDO, turn=1))
        state.assert_fact(absent(state, ABDO, turn=3))
        state.assert_fact(present(state, ABDO, turn=8))
        assert state.status_of(ABDO).revision_span() == (3, 8)

    def test_repeating_the_same_polarity_is_not_a_revision(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        state.assert_fact(present(state, ABDO, turn=5))
        assert not state.status_of(ABDO).has_revisions()
        assert state.status_of(ABDO).revision_span() is None

    def test_direct_beats_prefill_regardless_of_order(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(FEVER), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED, origin=Origin.PREFILL,
            )
        )
        state.assert_fact(absent(state, FEVER, turn=3))
        assert state.status_of(FEVER).polarity is Polarity.ABSENT

    def test_prefill_does_not_override_a_later_direct_denial(self, state):
        state.assert_fact(absent(state, FEVER, turn=3))
        state.assert_fact(
            Assertion(
                concept=concept(FEVER), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED, origin=Origin.PREFILL,
            )
        )
        assert state.status_of(FEVER).polarity is Polarity.ABSENT, (
            "an imported record must not silently overwrite what the patient said"
        )

    def test_resolve_is_pure_and_order_independent(self, schema):
        a = Assertion(concept=concept(ABDO), seq=0, polarity=Polarity.PRESENT,
                      certainty=Certainty.ASSERTED)
        b = Assertion(concept=concept(ABDO), seq=1, polarity=Polarity.ABSENT,
                      certainty=Certainty.ASSERTED)
        assert resolve([a, b], schema) == resolve([b, a], schema)

    def test_resolve_does_not_mutate_its_input(self, schema):
        log = [
            Assertion(concept=concept(ABDO), seq=0, polarity=Polarity.PRESENT,
                      certainty=Certainty.ASSERTED)
        ]
        snapshot = list(log)
        resolve(log, schema)
        assert log == snapshot


class TestNoDataReasons:
    def test_asked_unknown_is_recorded(self, state):
        state.assert_fact(
            Assertion(concept=concept(FEVER), seq=state.next_seq(),
                      no_data_reason=NoDataReason.ASKED_UNKNOWN,
                      provenance=Provenance(turn_index=4))
        )
        assert state.status_of(FEVER).no_data_reason is NoDataReason.ASKED_UNKNOWN

    def test_refused_is_not_listed_as_unresolved(self, state):
        state.assert_fact(
            Assertion(concept=concept(FEVER), seq=state.next_seq(),
                      no_data_reason=NoDataReason.REFUSED)
        )
        assert state.unresolved() == [], "a refusal must not be re-asked"

    def test_asked_unknown_is_listed_as_unresolved(self, state):
        state.assert_fact(
            Assertion(concept=concept(FEVER), seq=state.next_seq(),
                      no_data_reason=NoDataReason.ASKED_UNKNOWN)
        )
        assert [k.code for k in state.unresolved()] == [FEVER]

    def test_answer_after_unknown_clears_it(self, state):
        state.assert_fact(
            Assertion(concept=concept(FEVER), seq=state.next_seq(),
                      no_data_reason=NoDataReason.ASKED_UNKNOWN)
        )
        state.assert_fact(present(state, FEVER, turn=7))
        assert state.unresolved() == []
        assert state.status_of(FEVER).polarity is Polarity.PRESENT


class TestQuestionLog:
    def test_asked_is_independent_from_fact_state(self, state):
        state.record_question(AskedQuestion(FEVER, turn_index=3, wording="Fievre ?"))
        assert state.was_asked(FEVER)
        assert state.status_of(FEVER) is None, (
            "asking is not answering: the fact must stay unset"
        )


# ---------------------------------------------------------------------------
# Hierarchical propagation
# ---------------------------------------------------------------------------

class TestInference:
    def test_absence_is_inferred_for_any_descendant(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        assert state.status_of(RLQ).polarity is Polarity.ABSENT
        assert state.status_of(RLQ).is_inherited
        assert state.status_of(EPIGASTRIC).polarity is Polarity.ABSENT

    def test_nothing_is_materialised_in_the_log(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        assert len(state.assertions) == 1, "a broad denial must not expand the log"
        assert state.facts_for(RLQ, infer=False) == []

    def test_presence_is_not_inferred(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        assert state.status_of(RLQ) is None, (
            "pain somewhere in the abdomen says nothing about the RLQ"
        )

    def test_stated_descendant_wins_over_inference(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        state.assert_fact(present(state, RLQ, turn=6))
        fact = state.status_of(RLQ)
        assert fact.polarity is Polarity.PRESENT
        assert not fact.is_inherited

    def test_an_earlier_statement_survives_a_later_vaguer_denial(self, state):
        state.assert_fact(present(state, RLQ, turn=2))
        state.assert_fact(absent(state, ABDO, turn=6))
        assert state.status_of(RLQ).polarity is Polarity.PRESENT, (
            "a vague later denial must not erase a precise earlier report"
        )

    def test_nearest_ancestor_decides(self, state):
        """Pain denied at the top, abdominal pain stated below: the RLQ
        inherits nothing, because the nearer statement stops the walk."""
        state.assert_fact(absent(state, PAIN, turn=1))
        state.assert_fact(present(state, ABDO, turn=3))
        assert state.status_of(ABDO).polarity is Polarity.PRESENT
        assert state.status_of(RLQ) is None

    def test_denial_at_the_top_reaches_the_leaves(self, state):
        state.assert_fact(absent(state, PAIN, turn=1))
        assert state.status_of(RLQ).polarity is Polarity.ABSENT
        assert state.status_of(RLQ).current.inherited_from == PAIN

    def test_inference_does_not_count_as_a_revision(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        state.assert_fact(present(state, RLQ, turn=6))
        assert not state.status_of(RLQ).has_revisions(), (
            "a contradiction with an inferred value is not a patient contradiction"
        )

    def test_inferred_fact_names_its_source(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        assert state.status_of(RLQ).current.inherited_from == ABDO

    def test_inferred_fact_carries_no_attributes(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        assert state.status_of(RLQ).current.attributes == {}

    def test_inferred_fact_does_not_reuse_the_source_verbatim(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED,
                provenance=Provenance(turn_index=2,
                                      verbatim="je n'ai pas mal au ventre"),
            )
        )
        assert state.status_of(RLQ).current.provenance.verbatim == "", (
            "an inferred fact must not claim the patient said it"
        )

    def test_inferred_fact_does_not_reuse_the_source_temporality(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED,
                temporality=Temporality(
                    onset=TimeInterval(earliest=datetime(2026, 11, 1)),
                    course=Course.ONGOING,
                ),
            )
        )
        assert state.status_of(RLQ).current.temporality.onset.is_unbounded

    def test_qualified_ancestor_is_not_a_source_of_inference(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED,
                attributes={"site": AttributeValue(raw="epigastric",
                                                   normalized="epigastric")},
            )
        )
        assert state.status_of(RLQ) is None, (
            "a denial about one site cannot be transferred to another"
        )

    def test_inference_is_pure_and_repeatable(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        stated = state.facts()
        first = infer_absence(RLQ, TemporalContext.CURRENT_EPISODE, stated,
                              state.hierarchy.ancestors)
        second = infer_absence(RLQ, TemporalContext.CURRENT_EPISODE, stated,
                               state.hierarchy.ancestors)
        assert first == second

    def test_read_cost_does_not_depend_on_how_broad_the_denial_is(self, state):
        """A single ancestor walk from the queried concept. Nothing scales
        with the size of the denied concept's subtree."""
        state.assert_fact(absent(state, PAIN, turn=1))
        state.hierarchy.calls = 0
        state.status_of(RLQ)
        assert state.hierarchy.calls == 1

    def test_repeated_reads_hit_no_terminology_at_all(self, state):
        state.assert_fact(absent(state, PAIN, turn=1))
        state.status_of(RLQ)
        state.hierarchy.calls = 0
        for _ in range(50):
            state.status_of(RLQ)
        assert state.hierarchy.calls == 0, (
            "ancestor closures are reference data; one lookup per concept is enough"
        )
        assert state.status_of(RLQ).polarity is Polarity.ABSENT

    def test_a_new_assertion_invalidates_the_resolved_view(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        assert state.status_of(ABDO).polarity is Polarity.PRESENT
        state.assert_fact(absent(state, ABDO, turn=9))
        assert state.status_of(ABDO).polarity is Polarity.ABSENT

    def test_denial_survives_a_qualified_statement_on_the_same_concept(self, state):
        """The regression that the quantifier rule exists to prevent."""
        state.assert_fact(absent(state, ABDO, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"site": AttributeValue(raw="epigastric",
                                                   normalized="epigastric")},
                provenance=Provenance(turn_index=5),
            )
        )
        assert state.status_of(RLQ).polarity is Polarity.ABSENT, (
            "a broad denial must not be swallowed by a later qualified report"
        )

    def test_resolution_cost_does_not_scale_with_the_log(self, state):
        for turn in range(1, 8):
            state.assert_fact(present(state, ABDO, turn=turn))
        state.hierarchy.calls = 0
        state.facts()
        assert state.hierarchy.calls <= 1, (
            "seven assertions on one concept must not cost seven lookups"
        )

    def test_inference_respects_the_temporal_context(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        assert state.status_of(RLQ, TemporalContext.PAST_HISTORY) is None

    def test_inference_can_be_switched_off_for_evaluation(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        assert state.status_of(RLQ, infer=False) is None
        assert state.status_of(RLQ, infer=True) is not None


class TestPropagationIdentityCollision:
    def test_qualified_direct_assertion_overrides_unqualified_inheritance(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(RLQ), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"site": AttributeValue(raw="rlq", normalized="rlq")},
                provenance=Provenance(turn_index=6),
            )
        )
        rlq_facts = [f for k, f in state.facts().items() if k.code == RLQ]
        assert len(rlq_facts) == 1, (
            "the state must not hold RLQ as both ABSENT (inferred) and PRESENT (stated)"
        )


# ---------------------------------------------------------------------------
# Fact identity
# ---------------------------------------------------------------------------

class TestFactKey:
    def test_temporal_context_separates_facts(self, state):
        state.assert_fact(present(state, FEVER, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(FEVER), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                temporal_context=TemporalContext.PAST_HISTORY,
            )
        )
        assert len(state.facts()) == 2

    def test_laterality_separates_facts(self, state):
        for side, turn in (("left", 2), ("right", 4)):
            state.assert_fact(
                Assertion(
                    concept=concept(KNEE), seq=state.next_seq(),
                    polarity=Polarity.PRESENT, certainty=Certainty.ASSERTED,
                    attributes={"laterality": AttributeValue(raw=side, normalized=side)},
                    provenance=Provenance(turn_index=turn),
                )
            )
        assert len(state.facts()) == 2

    def test_non_identity_attributes_do_not_split_facts(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"severity": AttributeValue(raw="4", normalized=4.0,
                                                       unit="nrs_0_10")},
            )
        )
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"severity": AttributeValue(raw="8", normalized=8.0,
                                                       unit="nrs_0_10")},
            )
        )
        assert len(state.facts()) == 1

    def test_key_is_hashable(self, schema):
        a = Assertion(concept=concept(ABDO), seq=0, polarity=Polarity.PRESENT,
                      certainty=Certainty.ASSERTED)
        assert hash(FactKey.of(a, schema))

    def test_refining_a_fact_does_not_duplicate_it(self, state):
        """'My knee hurts' then 'it's the left one' is one fact, refined."""
        state.assert_fact(present(state, KNEE, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
                provenance=Provenance(turn_index=4),
            )
        )
        assert len(state.facts()) == 1

    def test_falsy_normalized_value_is_not_replaced_by_raw(self, schema):
        a = Assertion(
            concept=concept(KNEE), seq=0, polarity=Polarity.PRESENT,
            certainty=Certainty.ASSERTED,
            attributes={"laterality": AttributeValue(raw="LEFT KNEE", normalized="")},
        )
        assert FactKey.of(a, schema).qualifiers == (("laterality", ""),)


# ---------------------------------------------------------------------------
# Attribute schema
# ---------------------------------------------------------------------------

class TestAttributeSchema:
    def test_constraints_are_inherited_from_ancestors(self, schema):
        assert "severity" in schema.constraints_for(RLQ)

    def test_own_constraints_are_merged_with_inherited(self, schema):
        keys = schema.constraints_for(RLQ)
        assert {"severity", "site", "rebound"} <= set(keys)

    def test_unknown_attribute_is_reported(self, schema):
        problems = schema.validate(ABDO, {"temperature": AttributeValue(raw="39")})
        assert problems and "not allowed" in problems[0]

    def test_wrong_type_is_reported(self, schema):
        problems = schema.validate(
            ABDO, {"severity": AttributeValue(raw="beaucoup", normalized="beaucoup")}
        )
        assert any("expects a number" in p for p in problems)

    def test_wrong_unit_is_reported(self, schema):
        problems = schema.validate(
            ABDO, {"severity": AttributeValue(raw="7", normalized=7.0, unit="vas_0_100")}
        )
        assert any("unit" in p for p in problems)

    def test_missing_attribute_skips_value_checks(self, schema):
        value = AttributeValue.missing(NoDataReason.NOT_ASKED)
        assert schema.validate(ABDO, {"severity": value}) == []

    def test_identity_keys_are_sorted_and_stable(self, schema):
        assert schema.identity_keys(RLQ) == ("site",)

    def test_bool_is_not_accepted_as_a_number(self, schema):
        problems = schema.validate(
            ABDO, {"severity": AttributeValue(raw="oui", normalized=True)}
        )
        assert problems, "True is an int in Python; severity=True must be rejected"


# ---------------------------------------------------------------------------
# Temporality
# ---------------------------------------------------------------------------

class TestTemporality:
    NOW = datetime(2026, 11, 4, 12, 0)

    def test_bounds_are_ordered(self):
        with pytest.raises(ValueError, match="must not exceed"):
            TimeInterval(earliest=datetime(2026, 11, 4), latest=datetime(2026, 11, 1))

    def test_duration_bracket_for_an_ongoing_symptom(self):
        t = Temporality(
            onset=TimeInterval(earliest=datetime(2026, 11, 1),
                               latest=datetime(2026, 11, 2)),
            course=Course.ONGOING,
        )
        assert t.min_duration(self.NOW) == timedelta(days=2, hours=12)
        assert t.max_duration(self.NOW) == timedelta(days=3, hours=12)

    def test_unbounded_onset_yields_no_duration(self):
        t = Temporality()
        assert t.min_duration(self.NOW) is None
        assert t.max_duration(self.NOW) is None

    def test_resolved_symptom_uses_the_resolution_bounds(self):
        t = Temporality(
            onset=TimeInterval(earliest=datetime(2026, 10, 1),
                               latest=datetime(2026, 10, 2)),
            resolution=TimeInterval(earliest=datetime(2026, 10, 5),
                                    latest=datetime(2026, 10, 6)),
            course=Course.RESOLVED,
        )
        assert t.min_duration(self.NOW) == timedelta(days=3)
        assert t.max_duration(self.NOW) == timedelta(days=5)

    def test_duration_never_goes_negative(self):
        t = Temporality(
            onset=TimeInterval(earliest=datetime(2026, 11, 3),
                               latest=datetime(2026, 11, 3)),
            resolution=TimeInterval(earliest=datetime(2026, 11, 1),
                                    latest=datetime(2026, 11, 1)),
        )
        assert t.min_duration(self.NOW) == timedelta(0)

    def test_no_hidden_clock(self):
        t = Temporality(onset=TimeInterval(latest=datetime(2026, 11, 1)),
                        course=Course.ONGOING)
        assert t.min_duration(datetime(2026, 11, 2)) == timedelta(days=1)
        assert t.min_duration(datetime(2026, 11, 3)) == timedelta(days=2)

    def test_half_bounded_resolution_still_yields_a_min_duration(self):
        t = Temporality(
            onset=TimeInterval(earliest=datetime(2026, 10, 1),
                               latest=datetime(2026, 10, 2)),
            resolution=TimeInterval(latest=datetime(2026, 10, 6)),
            course=Course.RESOLVED,
        )
        assert t.min_duration(self.NOW) is not None


# ---------------------------------------------------------------------------
# Immutability of the append-only log
# ---------------------------------------------------------------------------

class TestImmutability:
    def test_assertion_fields_are_frozen(self):
        a = Assertion(concept=concept(), seq=0, polarity=Polarity.PRESENT,
                      certainty=Certainty.ASSERTED)
        with pytest.raises(Exception):
            a.polarity = Polarity.ABSENT

    def test_attributes_cannot_be_mutated_after_construction(self):
        attrs = {"severity": AttributeValue(raw="4", normalized=4.0, unit="nrs_0_10")}
        a = Assertion(concept=concept(), seq=0, polarity=Polarity.PRESENT,
                      certainty=Certainty.ASSERTED, attributes=attrs)
        attrs["severity"] = AttributeValue(raw="9", normalized=9.0, unit="nrs_0_10")
        assert a.attributes["severity"].normalized == 4.0, (
            "the caller still holds a reference into an append-only record"
        )

    def test_assertion_is_hashable(self):
        a = Assertion(concept=concept(), seq=0, polarity=Polarity.PRESENT,
                      certainty=Certainty.ASSERTED,
                      attributes={"severity": AttributeValue(raw="4", normalized=4.0)})
        assert hash(a)


# ---------------------------------------------------------------------------
# API contract warts
# ---------------------------------------------------------------------------

class TestApiContract:
    def test_validation_problem_is_recorded_not_fatal(self, state):
        """A malformed attribute must not cost us the patient's statement."""
        bad = Assertion(
            concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.PRESENT,
            certainty=Certainty.ASSERTED,
            attributes={"temperature": AttributeValue(raw="39", normalized=39.0)},
        )
        state.assert_fact(bad)
        assert state.status_of(ABDO).polarity is Polarity.PRESENT
        assert len(state.issues) == 1
        assert state.issues[0].concept_code == ABDO

    def test_strict_mode_rejects_and_leaves_no_trace(self, state):
        bad = Assertion(
            concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.PRESENT,
            certainty=Certainty.ASSERTED,
            attributes={"temperature": AttributeValue(raw="39", normalized=39.0)},
        )
        with pytest.raises(ValueError):
            state.assert_fact(bad, strict=True)
        assert state.assertions == []
        assert state.issues == []

    def test_status_of_is_unambiguous_when_several_qualified_facts_exist(self, state):
        for side in ("left", "right"):
            state.assert_fact(
                Assertion(
                    concept=concept(KNEE), seq=state.next_seq(),
                    polarity=Polarity.PRESENT, certainty=Certainty.ASSERTED,
                    attributes={"laterality": AttributeValue(raw=side, normalized=side)},
                )
            )
        with pytest.raises(AmbiguousFactError):
            state.status_of(KNEE)
        assert len(state.facts_for(KNEE)) == 2

    def test_unresolved_covers_concepts_never_mentioned(self, schema, hierarchy):
        state = PatientState(schema=schema, hierarchy=hierarchy,
                             expected_concepts=(ABDO, FEVER))
        state.assert_fact(present(state, ABDO, turn=2))
        assert FEVER in [k.code for k in state.unresolved()], (
            "without a reference checklist the questioning module cannot use unresolved()"
        )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_current_version_passes_through(self):
        payload = {"schema_version": SCHEMA_VERSION, "assertions": []}
        assert migrate(payload) is payload

    def test_older_version_is_refused_loudly(self):
        with pytest.raises(NotImplementedError):
            migrate({"schema_version": "0.9.0"})

    def test_state_round_trips_through_serialization(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        payload = state.to_dict()
        restored = PatientState.from_dict(payload, schema=state.schema,
                                          hierarchy=state.hierarchy)
        assert restored.status_of(ABDO).polarity is Polarity.PRESENT


# ---------------------------------------------------------------------------
# End-to-end interview
# ---------------------------------------------------------------------------

class TestInterviewScenario:
    def test_full_pre_consultation_flow(self, state):
        state.record_question(AskedQuestion(ABDO, 1, "Qu'est-ce qui vous amene ?"))
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                temporality=Temporality(
                    onset=TimeInterval(earliest=datetime(2026, 11, 1),
                                       latest=datetime(2026, 11, 2)),
                    course=Course.ONGOING,
                ),
                attributes={
                    "severity": AttributeValue.missing(NoDataReason.NOT_ASKED),
                },
                provenance=Provenance(turn_index=1, verbatim="j'ai mal au ventre",
                                      informant=Informant.SELF,
                                      reliability=Reliability.GOOD,
                                      extraction_confidence=ExtractionConfidence.HIGH),
            )
        )
        state.record_question(AskedQuestion(FEVER, 2, "Avez-vous de la fievre ?"))
        state.assert_fact(
            Assertion(
                concept=concept(FEVER), seq=state.next_seq(),
                no_data_reason=NoDataReason.ASKED_UNKNOWN,
                provenance=Provenance(turn_index=2, verbatim="je ne sais pas",
                                      extraction_confidence=ExtractionConfidence.HIGH),
            )
        )
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.ABSENT,
                certainty=Certainty.HEDGED,
                provenance=Provenance(turn_index=11, verbatim="en fait ca va mieux",
                                      extraction_confidence=ExtractionConfidence.MEDIUM),
            )
        )

        abdo = state.status_of(ABDO)
        assert abdo.polarity is Polarity.ABSENT
        assert abdo.current.certainty is Certainty.HEDGED
        assert abdo.has_revisions()
        assert abdo.revision_span() == (1, 11)
        assert state.contradictions() == [abdo]
        assert state.status_of(FEVER).no_data_reason is NoDataReason.ASKED_UNKNOWN
        assert state.was_asked(FEVER)
        assert state.status_of("25064002") is None
        assert len(abdo.history) == 2
        assert abdo.history[0].provenance.verbatim == "j'ai mal au ventre"


# ---------------------------------------------------------------------------
# Subsumption edge cases introduced by the fix
# ---------------------------------------------------------------------------

class TestSubsumption:
    def test_unqualified_denial_folds_into_every_qualified_variant(self, state):
        for side in ("left", "right"):
            state.assert_fact(
                Assertion(
                    concept=concept(KNEE), seq=state.next_seq(),
                    polarity=Polarity.PRESENT, certainty=Certainty.ASSERTED,
                    attributes={"laterality": AttributeValue(raw=side, normalized=side)},
                    provenance=Provenance(turn_index=2),
                )
            )
        state.assert_fact(absent(state, KNEE, turn=8))
        facts = state.facts_for(KNEE)
        assert len(facts) == 3, (
            "two named variants plus the universal denial, which also covers "
            "variants nobody has named"
        )
        assert all(f.polarity is Polarity.ABSENT for f in facts)

    def test_refinement_keeps_the_original_statement_in_history(self, state):
        state.assert_fact(present(state, KNEE, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
                provenance=Provenance(turn_index=4),
            )
        )
        fact = state.status_of(KNEE)
        assert fact.key.qualifiers == (("laterality", "left"),)
        assert [a.provenance.turn_index for a in fact.history] == [2, 4]

    def test_subsumption_does_not_cross_temporal_contexts(self, state):
        state.assert_fact(present(state, KNEE, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                temporal_context=TemporalContext.PAST_HISTORY,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
            )
        )
        assert len(state.facts()) == 2

    def test_without_a_schema_nothing_is_identity_bearing(self, hierarchy):
        plain = PatientState(hierarchy=hierarchy)
        for side in ("left", "right"):
            plain.assert_fact(
                Assertion(
                    concept=concept(KNEE), seq=plain.next_seq(),
                    polarity=Polarity.PRESENT, certainty=Certainty.ASSERTED,
                    attributes={"laterality": AttributeValue(raw=side, normalized=side)},
                )
            )
        assert len(plain.facts()) == 1


class TestSequenceNumbers:
    def test_seq_numbers_stay_unique_and_increasing(self, state):
        state.assert_fact(absent(state, ABDO, turn=2))
        state.assert_fact(present(state, FEVER, turn=4))
        seqs = [a.seq for a in state.assertions]
        assert seqs == sorted(set(seqs))
        assert state.next_seq() == max(seqs) + 1

    def test_log_size_is_bounded_by_the_interview(self, state):
        for turn, code in enumerate((PAIN, ABDO, FEVER, KNEE), start=1):
            state.assert_fact(absent(state, code, turn=turn))
        assert len(state.assertions) == 4


class TestRoundTrip:
    def test_round_trip_preserves_inherited_facts_and_issues(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(ABDO), seq=state.next_seq(), polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED,
                temporality=Temporality(
                    onset=TimeInterval(earliest=datetime(2026, 11, 1)),
                    course=Course.ONGOING,
                ),
                attributes={"temperature": AttributeValue(raw="39", normalized=39.0)},
                provenance=Provenance(turn_index=2, verbatim="pas de douleur",
                                      recorded_at=datetime(2026, 11, 4, 9, 0)),
            )
        )
        state.record_question(AskedQuestion(FEVER, 3, "Fievre ?"))
        restored = PatientState.from_dict(
            state.to_dict(), schema=state.schema, hierarchy=state.hierarchy
        )
        assert restored.status_of(RLQ).is_inherited
        assert len(restored.assertions) == len(state.assertions)
        assert restored.status_of(ABDO).current.provenance.verbatim == "pas de douleur"
        assert restored.status_of(ABDO).current.temporality.onset.earliest == datetime(2026, 11, 1)
        assert restored.issues == state.issues
        assert restored.was_asked(FEVER)

    def test_round_trip_is_idempotent(self, state):
        state.assert_fact(present(state, ABDO, turn=2))
        once = state.to_dict()
        twice = PatientState.from_dict(once, schema=state.schema).to_dict()
        assert once == twice


# ---------------------------------------------------------------------------
# Quantifier rule: what an unqualified assertion means
# ---------------------------------------------------------------------------

class TestQuantifier:
    def test_existential_statement_gets_no_fact_of_its_own(self, state):
        """'My knee hurts' then 'the left one': one fact, refined."""
        state.assert_fact(present(state, KNEE, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
                provenance=Provenance(turn_index=4),
            )
        )
        assert len(state.facts_for(KNEE)) == 1
        assert state.status_of(KNEE).key.qualifiers == (("laterality", "left"),)

    def test_universal_statement_keeps_a_fact_of_its_own(self, state):
        state.assert_fact(absent(state, KNEE, turn=2))
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
                provenance=Provenance(turn_index=6),
            )
        )
        keys = {f.key.qualifiers for f in state.facts_for(KNEE)}
        assert () in keys and (("laterality", "left"),) in keys

    def test_a_recorded_gap_is_universal_too(self, state):
        state.assert_fact(
            Assertion(concept=concept(KNEE), seq=state.next_seq(),
                      no_data_reason=NoDataReason.ASKED_UNKNOWN)
        )
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
            )
        )
        assert len(state.facts_for(KNEE)) == 2, (
            "not knowing about the knee is not a statement about one knee"
        )

    def test_a_later_universal_denial_reaches_every_named_variant(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
                provenance=Provenance(turn_index=2),
            )
        )
        state.assert_fact(absent(state, KNEE, turn=8))
        assert all(f.polarity is Polarity.ABSENT for f in state.facts_for(KNEE))


class TestVagueAnswers:
    def test_a_vague_present_report_is_flagged_for_follow_up(self, state):
        state.assert_fact(present(state, KNEE, turn=2))
        vague = state.underspecified()
        assert [f.key.code for f in vague] == [KNEE]

    def test_a_qualified_report_is_not_flagged(self, state):
        state.assert_fact(
            Assertion(
                concept=concept(KNEE), seq=state.next_seq(), polarity=Polarity.PRESENT,
                certainty=Certainty.ASSERTED,
                attributes={"laterality": AttributeValue(raw="left", normalized="left")},
            )
        )
        assert state.underspecified() == []

    def test_a_concept_with_no_identity_attributes_is_never_vague(self, state):
        state.assert_fact(present(state, FEVER, turn=2))
        assert state.underspecified() == []

    def test_a_denial_is_not_vague(self, state):
        state.assert_fact(absent(state, KNEE, turn=2))
        assert state.underspecified() == [], (
            "'no knee pain at all' needs no side; it is complete as it stands"
        )


class TestUnresolvedWithInference:
    def test_an_inferable_absence_is_not_re_asked(self, schema, hierarchy):
        state = PatientState(schema=schema, hierarchy=hierarchy,
                             expected_concepts=(ABDO, RLQ, FEVER))
        state.assert_fact(absent(state, ABDO, turn=2))
        remaining = [k.code for k in state.unresolved()]
        assert RLQ not in remaining, "already deducible from the abdominal denial"
        assert FEVER in remaining

    def test_an_unreachable_concept_is_still_asked(self, schema, hierarchy):
        state = PatientState(schema=schema, hierarchy=hierarchy,
                             expected_concepts=(RLQ,))
        state.assert_fact(present(state, ABDO, turn=2))
        assert [k.code for k in state.unresolved()] == [RLQ], (
            "presence upstream infers nothing, so the question still stands"
        )
