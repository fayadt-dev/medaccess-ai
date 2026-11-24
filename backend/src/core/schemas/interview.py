"""
API schemas for the MedAccess AI interview system.

Request and response contracts between the frontend and the backend, for:

    POST /interviews                  StartInterviewRequest  -> StartInterviewResponse
    POST /interviews/{id}/messages    PatientMessage         -> InterviewResponse
    GET  /interviews/{id}                                    -> InterviewStateResponse
    GET  /interviews/{id}/summary                            -> InterviewSummaryResponse
    errors                                                   -> ErrorResponse

The API representation is kept separate from the internal PatientState:
`FactView.from_fact` and `OrientationView.from_result` are the only places
that read internal objects, so the model can change without breaking the API.

Requests reject unknown fields. Responses are immutable.

Must NOT: contain medical reasoning, call the LLM, access the database,
generate questions, apply orientation rules.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.models.patient_state import ClinicalFact
from orientation.orientation_service import OrientationResult

MAX_MESSAGE_LENGTH = 2000

Category = Literal["abdominal_pain", "chest_pain", "fever", "headache", "respiratory"]
Language = Literal["fr", "en"]


class InterviewStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Response(BaseModel):
    model_config = ConfigDict(frozen=True)


def _not_blank(value: str | None) -> str | None:
    if value is not None and not value:
        raise ValueError("must not be empty or only whitespace")
    return value


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

class StartInterviewRequest(_Request):
    language: Language = "fr"
    category: Category | None = Field(
        default=None, description="Consultation motive if already known."
    )
    initial_statement: str | None = Field(
        default=None,
        max_length=MAX_MESSAGE_LENGTH,
        description="The patient's opening complaint, if given when starting.",
    )

    _check_statement = field_validator("initial_statement")(_not_blank)


class PatientMessage(_Request):
    content: str = Field(max_length=MAX_MESSAGE_LENGTH)

    _check_content = field_validator("content")(_not_blank)


# ---------------------------------------------------------------------------
# Views of internal objects
# ---------------------------------------------------------------------------

class FactView(_Response):
    """One fact of the patient state, as shown to the professional."""

    code: str
    display: str = ""
    temporal_context: str
    qualifiers: dict[str, str] = {}
    polarity: str | None = None
    certainty: str | None = None
    no_data_reason: str | None = None
    inferred: bool = False
    revised: bool = False
    source_turn: int | None = None
    verbatim: str = ""

    @classmethod
    def from_fact(cls, fact: ClinicalFact) -> "FactView":
        current = fact.current
        return cls(
            code=fact.key.code,
            display=current.concept.display,
            temporal_context=fact.key.temporal_context.value,
            qualifiers=dict(fact.key.qualifiers),
            polarity=current.polarity.value if current.polarity else None,
            certainty=current.certainty.value if current.certainty else None,
            no_data_reason=current.no_data_reason.value if current.no_data_reason else None,
            inferred=current.inherited_from is not None,
            revised=fact.has_revisions(),
            source_turn=current.provenance.turn_index,
            verbatim=current.provenance.verbatim,
        )


class OrientationView(_Response):
    level: str
    is_final: bool
    explanation: list[str]
    missing_concepts: list[str] = []

    @classmethod
    def from_result(cls, result: OrientationResult) -> "OrientationView":
        return cls(
            level=result.level.name,
            is_final=result.is_final,
            explanation=result.explanation(),
            missing_concepts=list(result.missing_concepts),
        )


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class StartInterviewResponse(_Response):
    interview_id: UUID
    status: InterviewStatus
    assistant_message: str
    created_at: datetime


class InterviewResponse(_Response):
    interview_id: UUID
    status: InterviewStatus
    turn_index: int = Field(ge=0)
    assistant_message: str | None = Field(
        default=None, description="Next question; None when the interview is over."
    )


class InterviewStateResponse(_Response):
    interview_id: UUID
    status: InterviewStatus
    turn_count: int = Field(ge=0)
    facts: list[FactView]
    contradictions: list[str] = Field(
        default=[], description="Codes of facts the patient changed during the interview."
    )
    orientation: OrientationView | None = None


class InterviewSummaryResponse(_Response):
    interview_id: UUID
    summary: str
    orientation: OrientationView
    facts: list[FactView]
    generated_at: datetime


class ErrorResponse(_Response):
    code: Literal[
        "interview_not_found",
        "interview_closed",
        "invalid_request",
        "internal_error",
    ]
    message: str
