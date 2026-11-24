"""
Patient state representation for MedAccess AI.

Internal representation of all patient information collected during a
pre-consultation interview.

Design decisions
----------------
1. Polarity, certainty and data-absence are THREE separate axes, not one enum.
   A fact carries either (polarity, certainty) or a no_data_reason, never both.
   This makes `UNKNOWN != NEGATIVE` a type-level impossibility rather than a
   convention to remember.

2. The state is an append-only log of Assertions. The current view is derived
   by a pure reduction function. Nothing is ever overwritten, so contradictions
   remain observable and every state is reproducible from its log.

3. Fact identity is (concept, temporal context, identity-bearing qualifiers
   such as laterality). An assertion WITHOUT qualifiers is read by its
   quantifier: "my knee hurts" is existential and folds into the qualified
   fact that later refines it; "my knee does not hurt" is universal, keeps a
   fact of its own and also applies to every qualified variant.

4. Hierarchical absence is INFERRED AT READ TIME by walking UP from the queried
   concept, never materialised by walking down. On a full SNOMED vocabulary a
   single broad denial has a six-figure descendant set; the ancestor closure of
   one concept is a few dozen codes. The log therefore holds only what was
   actually said, and inference is a bounded query-time operation.

5. Attributes are generic (key -> value) and validated against a declarative
   table loaded as data, not hard-coded per symptom. Validation is NEVER fatal
   by default: a malformed extraction must be reportable mid-consultation.

6. No wall-clock access, no I/O, no LLM call, no medical rule. Every function
   is pure; `now` is always injected by the caller.

This module MUST NOT: call an LLM, generate questions, diagnose, orient,
call external APIs, or contain medical decision rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

SCHEMA_VERSION = "1.0.0"


class PatientStateError(Exception):
    """Base class for every error raised by this module."""


class AmbiguousFactError(PatientStateError):
    """Several distinct facts share the requested concept code."""


# ---------------------------------------------------------------------------
# Axis 1 - polarity (what is asserted)
# ---------------------------------------------------------------------------

class Polarity(Enum):
    PRESENT = "present"
    ABSENT = "absent"


# ---------------------------------------------------------------------------
# Axis 2 - certainty of the SPEAKER (not of the extractor)
# ---------------------------------------------------------------------------

class Certainty(Enum):
    ASSERTED = "asserted"   # "I have a fever"
    HEDGED = "hedged"       # "I think", "maybe", "not sure"


# ---------------------------------------------------------------------------
# Axis 3 - reason a value is absent (mutually exclusive with polarity)
# ---------------------------------------------------------------------------

class NoDataReason(Enum):
    NOT_ASKED = "not_asked"              # never raised in the interview
    ASKED_UNKNOWN = "asked_unknown"      # asked, patient cannot answer
    REFUSED = "refused"                  # asked, patient declines
    NOT_APPLICABLE = "not_applicable"    # set upstream, never inferred here


class TemporalContext(Enum):
    """Part of the fact identity: fever now and fever last year are two facts."""
    CURRENT_EPISODE = "current_episode"
    PAST_HISTORY = "past_history"


class Course(Enum):
    ONGOING = "ongoing"
    RESOLVED = "resolved"
    EPISODIC = "episodic"
    UNSPECIFIED = "unspecified"


class Informant(Enum):
    SELF = "self"
    FAMILY = "family"
    CAREGIVER = "caregiver"
    PRIOR_RECORD = "prior_record"
    OTHER = "other"


class Reliability(Enum):
    GOOD = "good"
    LIMITED = "limited"
    LANGUAGE_BARRIER = "language_barrier"
    COGNITIVE_IMPAIRMENT = "cognitive_impairment"
    UNASSESSED = "unassessed"


class ExtractionConfidence(Enum):
    """Confidence of the EXTRACTOR that it understood correctly.

    Deliberately distinct from Certainty, which is the patient's own hedging.
    Banded rather than continuous so that downstream thresholds are stable
    across model versions.
    """
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Origin(Enum):
    DIRECT = "direct"        # explicitly asserted by an informant
    INHERITED = "inherited"  # derived from an ancestor concept
    PREFILL = "prefill"      # imported, not reconstructible from transcript


# ---------------------------------------------------------------------------
# Concept reference
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConceptRef:
    """A coded clinical concept.

    `system_version` is mandatory: a code stored three months ago may since have
    been deprecated or remapped. Without the version, old states silently rot.
    """
    code: str
    system: str = "http://snomed.info/sct"
    system_version: str = ""
    display: str = ""

    def __post_init__(self) -> None:
        if not self.code:
            raise ValueError("ConceptRef.code is required")
        if not self.system_version:
            raise ValueError(
                "ConceptRef.system_version is required; record the terminology "
                "release used at extraction time"
            )


# ---------------------------------------------------------------------------
# Temporality - bounded intervals so downstream can actually compute
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TimeInterval:
    """Imprecise instant, expressed as bounds. Either bound may be open.

    "since three days" -> earliest = now - 3d - tolerance, latest = now - 3d + tolerance
    "last winter"      -> earliest = 2024-12-01, latest = 2025-03-01
    """
    earliest: datetime | None = None
    latest: datetime | None = None

    def __post_init__(self) -> None:
        if (
            self.earliest is not None
            and self.latest is not None
            and self.earliest > self.latest
        ):
            raise ValueError("TimeInterval.earliest must not exceed .latest")

    @property
    def is_unbounded(self) -> bool:
        return self.earliest is None and self.latest is None


@dataclass(frozen=True)
class Temporality:
    onset: TimeInterval = field(default_factory=TimeInterval)
    resolution: TimeInterval | None = None
    course: Course = Course.UNSPECIFIED

    def min_duration(self, now: datetime) -> timedelta | None:
        """Shortest duration compatible with what the patient said.

        `now` is injected, never read from the system clock, so that replaying
        a log yields identical results.
        """
        end = self._end_lower(now)
        if self.onset.latest is None or end is None:
            return None
        return max(timedelta(0), end - self.onset.latest)

    def max_duration(self, now: datetime) -> timedelta | None:
        end = self._end_upper(now)
        if self.onset.earliest is None or end is None:
            return None
        return max(timedelta(0), end - self.onset.earliest)

    def _end_lower(self, now: datetime) -> datetime | None:
        """Earliest moment the symptom could have ended.

        A half-bounded resolution ("it stopped some time before Thursday")
        still bounds the end from below by the onset itself: nothing resolves
        before it begins. Falling back to the onset yields a usable zero rather
        than discarding the whole computation.
        """
        if self.resolution is None:
            return now
        if self.resolution.earliest is not None:
            return self.resolution.earliest
        return self.onset.earliest if self.onset.earliest is not None else None

    def _end_upper(self, now: datetime) -> datetime | None:
        if self.resolution is None:
            return now
        if self.resolution.latest is not None:
            return self.resolution.latest
        return now


# ---------------------------------------------------------------------------
# Generic attributes + declarative constraints
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AttributeValue:
    """Generic attribute slot.

    `raw` keeps what the patient said; `normalized` is what downstream computes
    on. Both are kept because normalization is lossy and sometimes wrong.
    """
    raw: str
    normalized: float | str | bool | None = None
    unit: str | None = None
    no_data_reason: NoDataReason | None = None

    @classmethod
    def missing(cls, reason: NoDataReason) -> "AttributeValue":
        return cls(raw="", normalized=None, unit=None, no_data_reason=reason)

    def key_value(self) -> str:
        """Stable string used in a fact key.

        `normalized` wins whenever it was set at all, including when it is an
        empty string, 0 or False. A falsy normalization is still a decision.
        """
        return str(self.normalized) if self.normalized is not None else self.raw


@dataclass(frozen=True)
class AttributeConstraint:
    key: str
    value_type: str                      # "number" | "string" | "bool"
    allowed_units: tuple[str, ...] = ()
    allowed_values: tuple[str, ...] = ()
    identity_bearing: bool = False       # participates in the fact key


class AttributeSchema:
    """Which attribute keys are legal for which concept.

    Loaded as DATA (from the terminology service or a config file), never
    hard-coded, so that adding a symptom does not mean writing a class.
    Lookup walks up the concept hierarchy: constraints declared on
    "abdominal pain" apply to all its descendants.

    `ConceptHierarchy.ancestors` must return ancestors nearest-first.
    """

    def __init__(
        self,
        by_concept: Mapping[str, Sequence[AttributeConstraint]],
        hierarchy: "ConceptHierarchy | None" = None,
    ) -> None:
        self._by_concept = {k: tuple(v) for k, v in by_concept.items()}
        self._hierarchy = hierarchy
        self._constraint_cache: dict[str, Mapping[str, AttributeConstraint]] = {}
        self._identity_cache: dict[str, tuple[str, ...]] = {}

    def constraints_for(self, code: str) -> Mapping[str, AttributeConstraint]:
        """Memoised: resolution asks for a concept's constraints once per
        assertion, and each miss costs one ancestor lookup. On a full
        terminology that is a network call, so the answer is cached for the
        life of the schema object. Both the table and the hierarchy are
        immutable reference data for a given release, so the cache cannot go
        stale; build a new AttributeSchema when the release changes.
        """
        cached = self._constraint_cache.get(code)
        if cached is not None:
            return cached
        chain = [code]
        if self._hierarchy is not None:
            chain += list(self._hierarchy.ancestors(code))
        merged: dict[str, AttributeConstraint] = {}
        for concept in reversed(chain):          # nearest declaration wins
            for constraint in self._by_concept.get(concept, ()):
                merged[constraint.key] = constraint
        merged = MappingProxyType(merged)
        self._constraint_cache[code] = merged
        return merged

    def identity_keys(self, code: str) -> tuple[str, ...]:
        cached = self._identity_cache.get(code)
        if cached is not None:
            return cached
        keys = tuple(
            sorted(
                key
                for key, constraint in self.constraints_for(code).items()
                if constraint.identity_bearing
            )
        )
        self._identity_cache[code] = keys
        return keys

    def validate(self, code: str, attributes: Mapping[str, AttributeValue]) -> list[str]:
        """Returns a list of problems. Never raises: a malformed extraction
        should be reportable, not fatal, mid-consultation."""
        problems: list[str] = []
        allowed = self.constraints_for(code)
        for key, value in attributes.items():
            constraint = allowed.get(key)
            if constraint is None:
                problems.append(f"attribute '{key}' not allowed for concept {code}")
                continue
            if value.no_data_reason is not None:
                continue
            if constraint.value_type == "number" and not _is_number(value.normalized):
                problems.append(f"attribute '{key}' expects a number")
            if constraint.value_type == "bool" and not isinstance(value.normalized, bool):
                problems.append(f"attribute '{key}' expects a boolean")
            if (
                constraint.allowed_units
                and value.unit is not None
                and value.unit not in constraint.allowed_units
            ):
                problems.append(f"unit '{value.unit}' not allowed for '{key}'")
            if (
                constraint.allowed_values
                and isinstance(value.normalized, str)
                and value.normalized not in constraint.allowed_values
            ):
                problems.append(f"value '{value.normalized}' not allowed for '{key}'")
        return problems


def _is_number(value: Any) -> bool:
    """bool is a subclass of int in Python; severity=True must not pass."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# Hierarchy provider - injected, so no ontology is baked into this module
# ---------------------------------------------------------------------------

class ConceptHierarchy(Protocol):
    """Read-only view over the terminology's subsumption graph.

    Only `ancestors` is required. SNOMED is a poly-hierarchy, so a concept may
    have several parents and the closure is a DAG, not a chain: implementations
    must return it ordered by distance, nearest first, because the nearest
    ancestor carrying a statement is the one that decides.

    Implementations are expected to cache aggressively. The closure of a
    concept is stable reference data for a given terminology release, and this
    module calls `ancestors` on every inferred read.
    """

    def ancestors(self, code: str) -> Iterable[str]:
        """Transitive ancestors of `code`, nearest first."""
        ...


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Provenance:
    turn_index: int | None = None
    verbatim: str = ""
    informant: Informant = Informant.SELF
    reliability: Reliability = Reliability.UNASSESSED
    extraction_confidence: ExtractionConfidence = ExtractionConfidence.HIGH
    extractor_version: str = ""
    recorded_at: datetime | None = None


# ---------------------------------------------------------------------------
# Assertion - the append-only unit
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Assertion:
    """One statement about one concept at one point in the interview.

    Invariant: exactly one of (polarity + certainty) or no_data_reason is set.

    `attributes` is copied and wrapped read-only at construction, so a caller
    holding the original dict cannot reach back into a recorded assertion.
    """
    concept: ConceptRef
    seq: int
    polarity: Polarity | None = None
    certainty: Certainty | None = None
    no_data_reason: NoDataReason | None = None
    temporal_context: TemporalContext = TemporalContext.CURRENT_EPISODE
    temporality: Temporality = field(default_factory=Temporality)
    attributes: Mapping[str, AttributeValue] = field(default_factory=dict, hash=False)
    provenance: Provenance = field(default_factory=Provenance)
    origin: Origin = Origin.DIRECT
    inherited_from: str | None = None

    def __post_init__(self) -> None:
        has_value = self.polarity is not None
        has_gap = self.no_data_reason is not None
        if has_value == has_gap:
            raise ValueError(
                "an Assertion carries either a polarity or a no_data_reason, "
                "never both and never neither"
            )
        if has_value and self.certainty is None:
            raise ValueError("certainty is required when polarity is set")
        if has_gap and self.attributes:
            raise ValueError("an absent-data assertion cannot carry attributes")
        if self.origin is Origin.INHERITED and self.inherited_from is None:
            raise ValueError("inherited assertions must record their source concept")
        object.__setattr__(
            self, "attributes", MappingProxyType(dict(self.attributes))
        )


def _qualifiers(
    assertion: Assertion, schema: "AttributeSchema | None"
) -> tuple[tuple[str, str], ...]:
    """Identity-bearing attributes of an assertion, sorted and stringified."""
    if schema is None:
        return ()
    return tuple(
        (key, assertion.attributes[key].key_value())
        for key in schema.identity_keys(assertion.concept.code)
        if key in assertion.attributes
    )


@dataclass(frozen=True)
class FactKey:
    """Identity of a fact, used for state resolution AND for evaluation matching.

    Deliberately excludes the turn index: two mentions of fever in the same
    episode are the same fact revised, not two facts. Includes the temporal
    context and identity-bearing attributes (laterality, site) so that
    "left knee pain" and "right knee pain" stay distinct.

    An assertion carrying NO qualifier does not get a key of its own when
    qualified siblings exist: see `resolve` for the subsumption rule.
    """
    code: str
    temporal_context: TemporalContext
    qualifiers: tuple[tuple[str, str], ...] = ()

    @classmethod
    def of(cls, assertion: Assertion, schema: AttributeSchema | None = None) -> "FactKey":
        return cls(
            code=assertion.concept.code,
            temporal_context=assertion.temporal_context,
            qualifiers=_qualifiers(assertion, schema),
        )


# ---------------------------------------------------------------------------
# Derived view
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClinicalFact:
    key: FactKey
    current: Assertion
    history: tuple[Assertion, ...]

    @property
    def polarity(self) -> Polarity | None:
        return self.current.polarity

    @property
    def no_data_reason(self) -> NoDataReason | None:
        return self.current.no_data_reason

    @property
    def is_inherited(self) -> bool:
        return self.current.origin is Origin.INHERITED

    def has_revisions(self) -> bool:
        """True if a direct assertion flipped polarity during the interview.

        Purely factual. Whether a 15-minute reversal means minimisation,
        anxiety or a genuinely fluctuating symptom is a medical judgement and
        belongs to another module.
        """
        return len(self._direct_polarities()) > 1

    def revision_span(self) -> tuple[int, int] | None:
        """Turns between which the most recent polarity flip happened.

        "Present" at turn 1, "present" at turn 5, "absent" at turn 9 gives
        (5, 9): the patient changed their answer between turns 5 and 9. This is
        the interval a downstream rule needs to reason about a reversal; the
        first mention (turn 1) says nothing about how fast the answer changed.

        Returns None when there was no flip, or when the turns are unknown.
        """
        statements = [
            a
            for a in self.history
            if a.origin is Origin.DIRECT
            and a.polarity is not None
            and a.provenance.turn_index is not None
        ]
        for previous, current in reversed(list(zip(statements, statements[1:]))):
            if previous.polarity is not current.polarity:
                return (previous.provenance.turn_index, current.provenance.turn_index)
        return None

    def _direct_polarities(self) -> set[Polarity]:
        return {
            a.polarity
            for a in self.history
            if a.origin is Origin.DIRECT and a.polarity is not None
        }


# ---------------------------------------------------------------------------
# Question log - separate from fact state
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AskedQuestion:
    """A question was asked. That is not the same as the answer being known:
    a fact can stay NOT_ASKED-equivalent if the question was misunderstood."""
    concept_code: str
    turn_index: int
    wording: str
    attribute_key: str | None = None


@dataclass(frozen=True)
class ValidationIssue:
    seq: int
    concept_code: str
    problem: str


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

_ORIGIN_RANK = {Origin.DIRECT: 2, Origin.PREFILL: 1, Origin.INHERITED: 0}


def _wins(candidate: Assertion, incumbent: Assertion) -> bool:
    """Precedence: direct > prefill > inherited, then most recent wins."""
    cand_rank = _ORIGIN_RANK[candidate.origin]
    inc_rank = _ORIGIN_RANK[incumbent.origin]
    if cand_rank != inc_rank:
        return cand_rank > inc_rank
    return candidate.seq > incumbent.seq


def _is_universal(assertion: Assertion) -> bool:
    """True when an unqualified assertion speaks about the concept as a whole.

    Negation flips the quantifier. "My knee hurts" is existential -- there is
    some painful knee, and the speaker may still say which. "My knee does not
    hurt" is universal: no knee hurts, including the variants nobody has named
    yet. A recorded gap is universal too: not knowing about the knee is not a
    statement about one particular knee.

    This is grammar, not clinical judgement, which is why it belongs here.
    """
    return assertion.polarity is Polarity.ABSENT or assertion.no_data_reason is not None


def resolve(
    assertions: Sequence[Assertion],
    schema: AttributeSchema | None = None,
) -> dict[FactKey, ClinicalFact]:
    """Pure reduction from the assertion log to the current view.

    Within one (concept, temporal context), an assertion carrying no
    identity-bearing qualifier is handled according to its quantifier
    (`_is_universal`):

    - existential ("my knee hurts") is under-specified. It folds into every
      qualified sibling and gets no fact of its own, so a later "the left one"
      refines rather than duplicates.
    - universal ("my knee does not hurt") also reaches every qualified
      sibling, but keeps a fact of its own, because it covers variants that
      have not been named. That standalone fact is what hierarchical inference
      reads from: without it, a broad denial would be swallowed by the first
      qualified statement and lost for every descendant concept.

    Qualifier signatures are computed once per assertion rather than once per
    (assertion, signature) pair.
    """
    groups: dict[
        tuple[str, TemporalContext], list[tuple[tuple[tuple[str, str], ...], Assertion]]
    ] = {}
    for assertion in sorted(assertions, key=lambda a: a.seq):
        groups.setdefault(
            (assertion.concept.code, assertion.temporal_context), []
        ).append((_qualifiers(assertion, schema), assertion))

    facts: dict[FactKey, ClinicalFact] = {}
    for (code, context), members in groups.items():
        qualified = {signature for signature, _ in members if signature}
        unqualified = [assertion for signature, assertion in members if not signature]

        targets = set(qualified)
        if not qualified or any(_is_universal(a) for a in unqualified):
            targets.add(())

        for signature in targets:
            scope = [
                assertion
                for member_signature, assertion in members
                if member_signature == signature or not member_signature
            ]
            winner = scope[0]
            for candidate in scope[1:]:
                if _wins(candidate, winner):
                    winner = candidate
            key = FactKey(code=code, temporal_context=context, qualifiers=signature)
            facts[key] = ClinicalFact(key=key, current=winner, history=tuple(scope))
    return facts


def _inferred_from(source: Assertion, code: str) -> Assertion:
    """Rebuild an assertion as an inference about a descendant concept.

    The source's verbatim and dates are NOT carried over: an inferred fact must
    not claim the patient said anything about that concept, nor borrow an onset
    that belongs to another one. The seq is the source's, because the inference
    is not a new event in the log.

    An inference drawn from an imported record stays PREFILL: where a fact
    ultimately comes from matters more than the fact that it was derived, and
    `inherited_from` already records the derivation.
    """
    return replace(
        source,
        concept=replace(source.concept, code=code, display=""),
        temporality=Temporality(course=source.temporality.course),
        attributes={},
        provenance=Provenance(
            turn_index=source.provenance.turn_index,
            verbatim="",
            informant=source.provenance.informant,
            reliability=source.provenance.reliability,
            extraction_confidence=source.provenance.extraction_confidence,
            extractor_version=source.provenance.extractor_version,
            recorded_at=source.provenance.recorded_at,
        ),
        origin=Origin.INHERITED if source.origin is Origin.DIRECT else source.origin,
        inherited_from=source.concept.code,
    )


def infer_absence(
    code: str,
    temporal_context: TemporalContext,
    stated: Mapping[FactKey, ClinicalFact],
    ancestors: Callable[[str], Iterable[str]],
) -> ClinicalFact | None:
    """Infer a concept's absence from the nearest ancestor that was denied.

    Walks UP from `code`, nearest ancestor first, and stops at the first one
    carrying an unqualified statement:

    - that statement is ABSENT  -> the concept is inferred absent;
    - anything else (PRESENT, or a recorded gap) -> no inference at all.

    Stopping at the first statement is what makes a precise report survive a
    vaguer one: "pain somewhere" denied at the top does not override "abdominal
    pain present" stated closer down.

    Presence never propagates downward: pain somewhere in the abdomen says
    nothing about the right lower quadrant. Qualified ancestor facts are
    ignored as sources, since a statement about one site cannot be transferred
    to a descendant whose site is unknown.

    `ancestors` is a callable rather than a hierarchy object so that the caller
    decides how lookups are cached. Returns None when nothing supports an
    inference.
    """
    for ancestor in ancestors(code):
        fact = stated.get(FactKey(code=ancestor, temporal_context=temporal_context))
        if fact is None:
            continue
        if fact.polarity is not Polarity.ABSENT:
            return None
        derived = _inferred_from(fact.current, code)
        key = FactKey(code=code, temporal_context=temporal_context)
        return ClinicalFact(key=key, current=derived, history=(derived,))
    return None
def _dump_dt(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _load_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _dump_enum(value: Enum | None) -> str | None:
    return value.value if value is not None else None


def _dump_interval(interval: TimeInterval) -> dict[str, Any]:
    return {"earliest": _dump_dt(interval.earliest), "latest": _dump_dt(interval.latest)}


def _load_interval(payload: Mapping[str, Any]) -> TimeInterval:
    return TimeInterval(
        earliest=_load_dt(payload.get("earliest")),
        latest=_load_dt(payload.get("latest")),
    )


def dump_assertion(assertion: Assertion) -> dict[str, Any]:
    return {
        "concept": {
            "code": assertion.concept.code,
            "system": assertion.concept.system,
            "system_version": assertion.concept.system_version,
            "display": assertion.concept.display,
        },
        "seq": assertion.seq,
        "polarity": _dump_enum(assertion.polarity),
        "certainty": _dump_enum(assertion.certainty),
        "no_data_reason": _dump_enum(assertion.no_data_reason),
        "temporal_context": assertion.temporal_context.value,
        "temporality": {
            "onset": _dump_interval(assertion.temporality.onset),
            "resolution": (
                _dump_interval(assertion.temporality.resolution)
                if assertion.temporality.resolution is not None
                else None
            ),
            "course": assertion.temporality.course.value,
        },
        "attributes": {
            key: {
                "raw": value.raw,
                "normalized": value.normalized,
                "unit": value.unit,
                "no_data_reason": _dump_enum(value.no_data_reason),
            }
            for key, value in assertion.attributes.items()
        },
        "provenance": {
            "turn_index": assertion.provenance.turn_index,
            "verbatim": assertion.provenance.verbatim,
            "informant": assertion.provenance.informant.value,
            "reliability": assertion.provenance.reliability.value,
            "extraction_confidence": assertion.provenance.extraction_confidence.value,
            "extractor_version": assertion.provenance.extractor_version,
            "recorded_at": _dump_dt(assertion.provenance.recorded_at),
        },
        "origin": assertion.origin.value,
        "inherited_from": assertion.inherited_from,
    }


def load_assertion(payload: Mapping[str, Any]) -> Assertion:
    temporality = payload["temporality"]
    provenance = payload["provenance"]
    return Assertion(
        concept=ConceptRef(**payload["concept"]),
        seq=payload["seq"],
        polarity=Polarity(payload["polarity"]) if payload["polarity"] else None,
        certainty=Certainty(payload["certainty"]) if payload["certainty"] else None,
        no_data_reason=(
            NoDataReason(payload["no_data_reason"])
            if payload["no_data_reason"]
            else None
        ),
        temporal_context=TemporalContext(payload["temporal_context"]),
        temporality=Temporality(
            onset=_load_interval(temporality["onset"]),
            resolution=(
                _load_interval(temporality["resolution"])
                if temporality["resolution"] is not None
                else None
            ),
            course=Course(temporality["course"]),
        ),
        attributes={
            key: AttributeValue(
                raw=value["raw"],
                normalized=value["normalized"],
                unit=value["unit"],
                no_data_reason=(
                    NoDataReason(value["no_data_reason"])
                    if value["no_data_reason"]
                    else None
                ),
            )
            for key, value in payload["attributes"].items()
        },
        provenance=Provenance(
            turn_index=provenance["turn_index"],
            verbatim=provenance["verbatim"],
            informant=Informant(provenance["informant"]),
            reliability=Reliability(provenance["reliability"]),
            extraction_confidence=ExtractionConfidence(
                provenance["extraction_confidence"]
            ),
            extractor_version=provenance["extractor_version"],
            recorded_at=_load_dt(provenance["recorded_at"]),
        ),
        origin=Origin(payload["origin"]),
        inherited_from=payload["inherited_from"],
    )


def migrate(payload: dict[str, Any]) -> dict[str, Any]:
    """Bring a serialized state up to SCHEMA_VERSION.

    Register one function per version step here. Enum values are stored as
    strings so that adding a member never breaks old payloads; renaming or
    removing one requires a migration step.
    """
    version = payload.get("schema_version", "0.0.0")
    if version == SCHEMA_VERSION:
        return payload
    raise NotImplementedError(f"no migration path from schema {version}")


# ---------------------------------------------------------------------------
# Patient state
# ---------------------------------------------------------------------------

@dataclass
class PatientState:
    """Append-only log plus the derived view.

    `expected_concepts` is the checklist the interview is meant to cover. It is
    a plain list of codes supplied by the caller, not a medical rule: without
    it, `unresolved()` can only report concepts that were explicitly recorded
    as missing, never the ones nobody has mentioned yet.

    Two caches keep reads cheap. The resolved view is memoised and invalidated
    by every append, because a questioning loop reads the state far more often
    than it writes to it. Ancestor closures are memoised because on a full
    terminology each lookup is a network call, and a checklist pass asks for
    hundreds of them.
    """
    schema_version: str = SCHEMA_VERSION
    assertions: list[Assertion] = field(default_factory=list)
    questions: list[AskedQuestion] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    expected_concepts: tuple[str, ...] = ()
    schema: AttributeSchema | None = None
    hierarchy: ConceptHierarchy | None = None

    _facts_cache: dict[FactKey, ClinicalFact] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _ancestor_cache: dict[str, tuple[str, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _seq_counter: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._seq_counter = max((a.seq for a in self.assertions), default=-1) + 1

    # -- writing ------------------------------------------------------------

    def next_seq(self) -> int:
        """O(1): the log only grows, so the counter never needs recomputing."""
        return self._seq_counter

    def assert_fact(
        self,
        assertion: Assertion,
        strict: bool = False,
    ) -> "PatientState":
        """Append an assertion. Nothing is derived at write time.

        Attribute problems are recorded in `issues` and the assertion is kept:
        losing a patient's statement because one attribute failed validation is
        worse than keeping it flagged. `strict=True` raises instead, for
        offline pipelines where a malformed extraction should fail loudly.
        """
        problems = self.validate_assertion(assertion)
        if problems and strict:
            raise ValueError("; ".join(problems))
        self.assertions.append(assertion)
        self.issues.extend(
            ValidationIssue(assertion.seq, assertion.concept.code, p) for p in problems
        )
        self._seq_counter = max(self._seq_counter, assertion.seq + 1)
        self._facts_cache = None
        return self

    def record_question(self, question: AskedQuestion) -> "PatientState":
        self.questions.append(question)
        return self

    def validate_assertion(self, assertion: Assertion) -> list[str]:
        if self.schema is None:
            return []
        return self.schema.validate(assertion.concept.code, assertion.attributes)

    # -- reading ------------------------------------------------------------

    def _ancestors_of(self, code: str) -> tuple[str, ...]:
        cached = self._ancestor_cache.get(code)
        if cached is None:
            if self.hierarchy is None:
                cached = ()
            else:
                cached = tuple(self.hierarchy.ancestors(code))
            self._ancestor_cache[code] = cached
        return cached

    def facts(self) -> dict[FactKey, ClinicalFact]:
        """Only what was actually stated.

        Inferred absences are deliberately absent from this mapping: on a full
        terminology their number is unbounded, so they are computed per concept
        on demand rather than enumerated. Use `status_of` or `facts_for` to get
        a concept's status with inference applied.
        """
        if self._facts_cache is None:
            self._facts_cache = resolve(self.assertions, self.schema)
        return dict(self._facts_cache)

    def facts_for(
        self,
        code: str,
        temporal_context: TemporalContext = TemporalContext.CURRENT_EPISODE,
        infer: bool = True,
    ) -> list[ClinicalFact]:
        """Every fact for a concept. Use this when a concept can be qualified
        (laterality, site) and several variants may coexist.

        With `infer`, an absence implied by a denied ancestor is returned when
        the concept itself was never stated. Pass `infer=False` to see only
        what the patient actually said, which is what evaluation against an
        annotated transcript should compare.
        """
        if self._facts_cache is None:
            self._facts_cache = resolve(self.assertions, self.schema)
        stated = self._facts_cache
        matches = [
            fact
            for key, fact in stated.items()
            if key.code == code and key.temporal_context is temporal_context
        ]
        if matches or not infer or self.hierarchy is None:
            return matches
        inferred = infer_absence(
            code, temporal_context, stated, self._ancestors_of
        )
        return [inferred] if inferred is not None else []

    def status_of(
        self,
        code: str,
        temporal_context: TemporalContext = TemporalContext.CURRENT_EPISODE,
        infer: bool = True,
    ) -> ClinicalFact | None:
        """The single fact for a concept.

        Returns None when nothing was stated and nothing can be inferred;
        callers must read that as NOT_ASKED, never as ABSENT. Raises when
        several qualified variants exist, rather than returning an arbitrary
        one.
        """
        matches = self.facts_for(code, temporal_context, infer=infer)
        if not matches:
            return None
        if len(matches) > 1:
            variants = ", ".join(str(dict(f.key.qualifiers)) for f in matches)
            raise AmbiguousFactError(
                f"{len(matches)} distinct facts for concept {code}: {variants}. "
                f"Use facts_for() and pick the variant you mean."
            )
        return matches[0]

    def was_asked(self, code: str) -> bool:
        return any(q.concept_code == code for q in self.questions)

    def contradictions(self) -> list[ClinicalFact]:
        return [fact for fact in self.facts().values() if fact.has_revisions()]

    def underspecified(self) -> list[ClinicalFact]:
        """Facts reported as present where a qualifier the schema expects is
        missing: "my knee hurts" with no side given.

        Nothing is guessed here. The questioning module decides whether the
        missing qualifier is worth a follow-up question; this only reports that
        the answer was vague.
        """
        if self.schema is None:
            return []
        return [
            fact
            for key, fact in self.facts().items()
            if not key.qualifiers
            and fact.polarity is Polarity.PRESENT
            and self.schema.identity_keys(key.code)
        ]

    def unresolved(self) -> list[FactKey]:
        """Concepts still worth asking about.

        Covers the recorded gaps (NOT_ASKED, ASKED_UNKNOWN) and the expected
        concepts that have no fact at all. A REFUSED concept is excluded, and
        so is one whose absence already follows from a denied ancestor:
        re-asking about the right lower quadrant after "no abdominal pain" is
        the exact behaviour the NOT_ASKED / ASKED_UNKNOWN split exists to
        prevent.
        """
        recoverable = {NoDataReason.NOT_ASKED, NoDataReason.ASKED_UNKNOWN}
        facts = self.facts()
        gaps = [
            key for key, fact in facts.items() if fact.no_data_reason in recoverable
        ]
        covered = {key.code for key in facts}
        for code in self.expected_concepts:
            if code in covered:
                continue
            if infer_absence(
                code, TemporalContext.CURRENT_EPISODE, facts, self._ancestors_of
            ) is not None:
                continue
            gaps.append(
                FactKey(code=code, temporal_context=TemporalContext.CURRENT_EPISODE)
            )
        return gaps

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "assertions": [dump_assertion(a) for a in self.assertions],
            "questions": [
                {
                    "concept_code": q.concept_code,
                    "turn_index": q.turn_index,
                    "wording": q.wording,
                    "attribute_key": q.attribute_key,
                }
                for q in self.questions
            ],
            "issues": [
                {"seq": i.seq, "concept_code": i.concept_code, "problem": i.problem}
                for i in self.issues
            ],
            "expected_concepts": list(self.expected_concepts),
        }

    @staticmethod
    def from_dict(
        payload: Mapping[str, Any],
        schema: AttributeSchema | None = None,
        hierarchy: ConceptHierarchy | None = None,
    ) -> "PatientState":
        """The schema and hierarchy are injected, never serialized: they are
        shared reference data whose own version lives on each ConceptRef."""
        payload = migrate(dict(payload))
        return PatientState(
            schema_version=SCHEMA_VERSION,
            assertions=[load_assertion(a) for a in payload["assertions"]],
            questions=[AskedQuestion(**q) for q in payload.get("questions", [])],
            issues=[ValidationIssue(**i) for i in payload.get("issues", [])],
            expected_concepts=tuple(payload.get("expected_concepts", ())),
            schema=schema,
            hierarchy=hierarchy,
        )
