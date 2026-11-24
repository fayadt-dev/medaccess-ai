"""
Persistence abstraction.

`InterviewRepository` is the only interface the rest of the backend uses to
store interviews, their messages, the patient state and the summary. Two
implementations:

- `InMemoryRepository` (this module), for unit tests and quick experiments;
- `PostgresRepository` (database/postgres.py), for the application.

Both pass the same contract tests (tests/integration/test_repository.py), so
code written against one behaves the same on the other.

The PatientState is stored whole, through its versioned `to_dict`. Its log is
append-only, so saving it again simply replaces the previous snapshot with a
longer one. Reference data (attribute schema, terminology hierarchy) is never
stored: it is injected again when the state is loaded.

Must NOT: contain medical reasoning, generate questions, call the LLM,
compute evaluation metrics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Literal
from uuid import UUID, uuid4

from core.models.patient_state import ConceptHierarchy, AttributeSchema, PatientState
from core.schemas.interview import InterviewStatus

Role = Literal["patient", "assistant"]
ROLES: tuple[str, ...] = ("patient", "assistant")
Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RepositoryError(Exception):
    """Base class for persistence errors."""


class InterviewNotFound(RepositoryError):
    def __init__(self, interview_id: UUID) -> None:
        super().__init__(f"interview {interview_id} not found")
        self.interview_id = interview_id


class InterviewClosed(RepositoryError):
    """Writing a message to an interview that is no longer in progress."""

    def __init__(self, interview_id: UUID, status: InterviewStatus) -> None:
        super().__init__(f"interview {interview_id} is {status.value}")
        self.interview_id = interview_id
        self.status = status


@dataclass(frozen=True)
class InterviewRecord:
    id: UUID
    created_at: datetime
    status: InterviewStatus
    language: str
    category: str | None = None


@dataclass(frozen=True)
class MessageRecord:
    interview_id: UUID
    turn_index: int
    role: Role
    content: str
    created_at: datetime


@dataclass(frozen=True)
class SummaryRecord:
    interview_id: UUID
    summary: str
    orientation_level: str
    generated_at: datetime


class InterviewRepository(ABC):
    """Storage for interviews. Every method raises InterviewNotFound for an
    unknown interview id."""

    @abstractmethod
    def create_interview(self, language: str, category: str | None = None) -> InterviewRecord:
        ...

    @abstractmethod
    def get_interview(self, interview_id: UUID) -> InterviewRecord:
        ...

    @abstractmethod
    def set_status(self, interview_id: UUID, status: InterviewStatus) -> InterviewRecord:
        ...

    @abstractmethod
    def add_message(self, interview_id: UUID, role: Role, content: str) -> MessageRecord:
        """Append a message. Turn indexes start at 0 and have no gaps.

        Raises InterviewClosed unless the interview is in progress.
        """

    @abstractmethod
    def list_messages(self, interview_id: UUID) -> list[MessageRecord]:
        """Messages in turn order."""

    @abstractmethod
    def save_state(self, interview_id: UUID, state: PatientState) -> None:
        """Replace the stored snapshot of the patient state."""

    @abstractmethod
    def load_state(
        self,
        interview_id: UUID,
        schema: AttributeSchema | None = None,
        hierarchy: ConceptHierarchy | None = None,
    ) -> PatientState | None:
        """The last saved state, or None if none was saved yet."""

    @abstractmethod
    def save_summary(
        self, interview_id: UUID, summary: str, orientation_level: str
    ) -> SummaryRecord:
        """Store the summary, replacing any previous one."""

    @abstractmethod
    def get_summary(self, interview_id: UUID) -> SummaryRecord | None:
        ...


class InMemoryRepository(InterviewRepository):
    """Dictionary-backed repository. Not thread-safe; for tests and scripts."""

    def __init__(self, clock: Clock = utc_now) -> None:
        self._clock = clock
        self._interviews: dict[UUID, InterviewRecord] = {}
        self._messages: dict[UUID, list[MessageRecord]] = {}
        self._states: dict[UUID, dict[str, Any]] = {}
        self._summaries: dict[UUID, SummaryRecord] = {}

    def create_interview(self, language: str, category: str | None = None) -> InterviewRecord:
        record = InterviewRecord(
            id=uuid4(),
            created_at=self._clock(),
            status=InterviewStatus.IN_PROGRESS,
            language=language,
            category=category,
        )
        self._interviews[record.id] = record
        self._messages[record.id] = []
        return record

    def get_interview(self, interview_id: UUID) -> InterviewRecord:
        try:
            return self._interviews[interview_id]
        except KeyError:
            raise InterviewNotFound(interview_id) from None

    def set_status(self, interview_id: UUID, status: InterviewStatus) -> InterviewRecord:
        record = replace(self.get_interview(interview_id), status=status)
        self._interviews[interview_id] = record
        return record

    def add_message(self, interview_id: UUID, role: Role, content: str) -> MessageRecord:
        interview = self.get_interview(interview_id)
        check_message(interview, role)
        messages = self._messages[interview_id]
        message = MessageRecord(
            interview_id=interview_id,
            turn_index=len(messages),
            role=role,
            content=content,
            created_at=self._clock(),
        )
        messages.append(message)
        return message

    def list_messages(self, interview_id: UUID) -> list[MessageRecord]:
        self.get_interview(interview_id)
        return list(self._messages[interview_id])

    def save_state(self, interview_id: UUID, state: PatientState) -> None:
        self.get_interview(interview_id)
        # Store the serialized form, like the database does, so that a later
        # change to the caller's object cannot alter what was saved.
        self._states[interview_id] = deepcopy(state.to_dict())

    def load_state(
        self,
        interview_id: UUID,
        schema: AttributeSchema | None = None,
        hierarchy: ConceptHierarchy | None = None,
    ) -> PatientState | None:
        self.get_interview(interview_id)
        payload = self._states.get(interview_id)
        if payload is None:
            return None
        return PatientState.from_dict(deepcopy(payload), schema=schema, hierarchy=hierarchy)

    def save_summary(
        self, interview_id: UUID, summary: str, orientation_level: str
    ) -> SummaryRecord:
        self.get_interview(interview_id)
        record = SummaryRecord(interview_id, summary, orientation_level, self._clock())
        self._summaries[interview_id] = record
        return record

    def get_summary(self, interview_id: UUID) -> SummaryRecord | None:
        self.get_interview(interview_id)
        return self._summaries.get(interview_id)


def check_message(interview: InterviewRecord, role: str) -> None:
    """Rules shared by every implementation before appending a message."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    if interview.status is not InterviewStatus.IN_PROGRESS:
        raise InterviewClosed(interview.id, interview.status)
