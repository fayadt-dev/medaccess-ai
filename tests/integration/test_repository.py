"""Contract tests run against every InterviewRepository implementation.

The PostgreSQL run needs DATABASE_URL (see .env.example) and is skipped
without it. The CI provides one.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import psycopg
import pytest

from core.models.patient_state import (
    Assertion,
    Certainty,
    ConceptRef,
    PatientState,
    Polarity,
    Provenance,
)
from core.schemas.interview import InterviewStatus
from database.postgres import PostgresRepository
from database.repository import (
    InMemoryRepository,
    InterviewClosed,
    InterviewNotFound,
)

FEVER = "386661006"


class TickingClock:
    """Deterministic clock: each call returns one second later."""

    def __init__(self):
        self.now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def postgres_repository():
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        pytest.skip("DATABASE_URL not set")
    repository = PostgresRepository(dsn, clock=TickingClock())
    repository.create_schema()
    with psycopg.connect(dsn) as conn:
        conn.execute("TRUNCATE interviews CASCADE")
    return repository


@pytest.fixture(
    params=[
        "memory",
        pytest.param("postgres", marks=pytest.mark.postgres),
    ]
)
def repo(request):
    if request.param == "memory":
        return InMemoryRepository(clock=TickingClock())
    return request.getfixturevalue("postgres_repository")


def fever_state(polarity=Polarity.PRESENT, turn=1):
    state = PatientState(expected_concepts=(FEVER,))
    state.assert_fact(
        Assertion(
            concept=ConceptRef(code=FEVER, system_version="2026-05-01"),
            seq=0,
            polarity=polarity,
            certainty=Certainty.HEDGED,
            provenance=Provenance(turn_index=turn, verbatim="je crois que oui"),
        )
    )
    return state


class TestInterviews:
    def test_create_and_get(self, repo):
        created = repo.create_interview("fr", "abdominal_pain")
        loaded = repo.get_interview(created.id)
        assert loaded == created
        assert loaded.status is InterviewStatus.IN_PROGRESS
        assert loaded.created_at.tzinfo is not None

    def test_category_is_optional(self, repo):
        assert repo.create_interview("en").category is None

    def test_unknown_interview(self, repo):
        with pytest.raises(InterviewNotFound):
            repo.get_interview(uuid4())

    def test_set_status(self, repo):
        interview = repo.create_interview("fr")
        updated = repo.set_status(interview.id, InterviewStatus.COMPLETED)
        assert updated.status is InterviewStatus.COMPLETED
        assert repo.get_interview(interview.id).status is InterviewStatus.COMPLETED

    def test_set_status_of_unknown_interview(self, repo):
        with pytest.raises(InterviewNotFound):
            repo.set_status(uuid4(), InterviewStatus.COMPLETED)


class TestMessages:
    def test_turns_start_at_zero_without_gaps(self, repo):
        interview = repo.create_interview("fr")
        repo.add_message(interview.id, "assistant", "Qu'est-ce qui vous amène ?")
        repo.add_message(interview.id, "patient", "J'ai mal au ventre.")
        repo.add_message(interview.id, "assistant", "Depuis quand ?")
        messages = repo.list_messages(interview.id)
        assert [m.turn_index for m in messages] == [0, 1, 2]
        assert [m.role for m in messages] == ["assistant", "patient", "assistant"]
        assert messages[1].content == "J'ai mal au ventre."

    def test_turns_are_per_interview(self, repo):
        first = repo.create_interview("fr")
        second = repo.create_interview("fr")
        repo.add_message(first.id, "patient", "a")
        assert repo.add_message(second.id, "patient", "b").turn_index == 0

    def test_unicode_is_preserved(self, repo):
        interview = repo.create_interview("fr")
        text = "J'ai 38,5 °C et des nausées — depuis hier 😕"
        repo.add_message(interview.id, "patient", text)
        assert repo.list_messages(interview.id)[0].content == text

    def test_closed_interview_refuses_messages(self, repo):
        interview = repo.create_interview("fr")
        repo.set_status(interview.id, InterviewStatus.ABANDONED)
        with pytest.raises(InterviewClosed):
            repo.add_message(interview.id, "patient", "encore là ?")
        assert repo.list_messages(interview.id) == []

    def test_unknown_role(self, repo):
        interview = repo.create_interview("fr")
        with pytest.raises(ValueError, match="role"):
            repo.add_message(interview.id, "doctor", "bonjour")

    def test_message_to_unknown_interview(self, repo):
        with pytest.raises(InterviewNotFound):
            repo.add_message(uuid4(), "patient", "bonjour")


class TestPatientState:
    def test_no_state_saved_yet(self, repo):
        interview = repo.create_interview("fr")
        assert repo.load_state(interview.id) is None

    def test_round_trip(self, repo):
        interview = repo.create_interview("fr")
        repo.save_state(interview.id, fever_state())
        loaded = repo.load_state(interview.id)
        fact = loaded.status_of(FEVER)
        assert fact.polarity is Polarity.PRESENT
        assert fact.current.certainty is Certainty.HEDGED
        assert fact.current.provenance.verbatim == "je crois que oui"
        assert loaded.expected_concepts == (FEVER,)

    def test_saving_again_replaces_the_snapshot(self, repo):
        interview = repo.create_interview("fr")
        state = fever_state()
        repo.save_state(interview.id, state)
        state.assert_fact(
            Assertion(
                concept=ConceptRef(code=FEVER, system_version="2026-05-01"),
                seq=state.next_seq(),
                polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED,
                provenance=Provenance(turn_index=5),
            )
        )
        repo.save_state(interview.id, state)
        loaded = repo.load_state(interview.id)
        assert loaded.status_of(FEVER).polarity is Polarity.ABSENT
        assert loaded.status_of(FEVER).has_revisions()

    def test_saved_snapshot_is_isolated_from_later_changes(self, repo):
        interview = repo.create_interview("fr")
        state = fever_state()
        repo.save_state(interview.id, state)
        state.assert_fact(
            Assertion(
                concept=ConceptRef(code=FEVER, system_version="2026-05-01"),
                seq=state.next_seq(),
                polarity=Polarity.ABSENT,
                certainty=Certainty.ASSERTED,
            )
        )
        assert len(repo.load_state(interview.id).assertions) == 1

    def test_state_of_unknown_interview(self, repo):
        with pytest.raises(InterviewNotFound):
            repo.save_state(uuid4(), fever_state())


class TestSummaries:
    def test_no_summary_yet(self, repo):
        interview = repo.create_interview("fr")
        assert repo.get_summary(interview.id) is None

    def test_save_and_replace(self, repo):
        interview = repo.create_interview("fr")
        repo.save_summary(interview.id, "first", "INSUFFICIENT_INFORMATION")
        saved = repo.save_summary(interview.id, "second", "STANDARD_CONSULTATION")
        loaded = repo.get_summary(interview.id)
        assert loaded == saved
        assert loaded.summary == "second"
        assert loaded.orientation_level == "STANDARD_CONSULTATION"

    def test_summary_of_unknown_interview(self, repo):
        with pytest.raises(InterviewNotFound):
            repo.get_summary(uuid4())


@pytest.mark.postgres
class TestPostgresSpecifics:
    def test_schema_creation_is_idempotent(self, postgres_repository):
        postgres_repository.create_schema()
        postgres_repository.create_schema()

    def test_concurrent_messages_get_distinct_turns(self, postgres_repository):
        interview = postgres_repository.create_interview("fr")

        def send(i):
            return postgres_repository.add_message(interview.id, "patient", f"m{i}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(send, range(20)))
        turns = [m.turn_index for m in postgres_repository.list_messages(interview.id)]
        assert turns == list(range(20))
