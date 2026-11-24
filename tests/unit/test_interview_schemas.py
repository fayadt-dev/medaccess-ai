"""Unit tests for core.schemas.interview."""

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from core.models.patient_state import (
    Assertion,
    Certainty,
    ConceptRef,
    NoDataReason,
    PatientState,
    Polarity,
    Provenance,
)
from core.schemas.interview import (
    MAX_MESSAGE_LENGTH,
    ErrorResponse,
    FactView,
    InterviewResponse,
    InterviewStateResponse,
    InterviewStatus,
    OrientationView,
    PatientMessage,
    StartInterviewRequest,
    StartInterviewResponse,
)
from orientation.orientation_service import assess
from rules.engine.rule_engine import parse_rules

FEVER = "386661006"


def say(state, polarity=None, no_data=None, turn=1, verbatim=""):
    state.assert_fact(
        Assertion(
            concept=ConceptRef(code=FEVER, system_version="2026-05-01", display="Fever"),
            seq=state.next_seq(),
            polarity=polarity,
            certainty=Certainty.HEDGED if polarity else None,
            no_data_reason=no_data,
            provenance=Provenance(turn_index=turn, verbatim=verbatim),
        )
    )


class TestRequests:
    def test_defaults(self):
        request = StartInterviewRequest()
        assert request.language == "fr"
        assert request.category is None

    def test_unknown_field_is_rejected(self):
        with pytest.raises(ValidationError):
            StartInterviewRequest(language="fr", age=42)

    def test_unknown_language_is_rejected(self):
        with pytest.raises(ValidationError):
            StartInterviewRequest(language="de")

    def test_unknown_category_is_rejected(self):
        with pytest.raises(ValidationError):
            StartInterviewRequest(category="back_pain")

    def test_message_is_stripped(self):
        assert PatientMessage(content="  j'ai mal  ").content == "j'ai mal"

    @pytest.mark.parametrize("content", ["", "   ", "\n\t"])
    def test_blank_message_is_rejected(self, content):
        with pytest.raises(ValidationError):
            PatientMessage(content=content)

    def test_blank_initial_statement_is_rejected(self):
        with pytest.raises(ValidationError):
            StartInterviewRequest(initial_statement="   ")

    def test_too_long_message_is_rejected(self):
        with pytest.raises(ValidationError):
            PatientMessage(content="a" * (MAX_MESSAGE_LENGTH + 1))

    def test_message_at_the_limit_is_accepted(self):
        assert PatientMessage(content="a" * MAX_MESSAGE_LENGTH)


class TestFactView:
    def test_present_fact(self):
        state = PatientState()
        say(state, Polarity.PRESENT, turn=3, verbatim="je crois que j'ai de la fièvre")
        view = FactView.from_fact(state.status_of(FEVER))
        assert view.code == FEVER
        assert view.display == "Fever"
        assert view.polarity == "present"
        assert view.certainty == "hedged"
        assert view.no_data_reason is None
        assert view.source_turn == 3
        assert view.verbatim == "je crois que j'ai de la fièvre"
        assert not view.revised

    def test_no_data_fact(self):
        state = PatientState()
        say(state, no_data=NoDataReason.ASKED_UNKNOWN)
        view = FactView.from_fact(state.status_of(FEVER))
        assert view.polarity is None and view.certainty is None
        assert view.no_data_reason == "asked_unknown"

    def test_revised_fact(self):
        state = PatientState()
        say(state, Polarity.PRESENT, turn=1)
        say(state, Polarity.ABSENT, turn=4)
        view = FactView.from_fact(state.status_of(FEVER))
        assert view.revised
        assert view.polarity == "absent"

    def test_views_are_immutable(self):
        state = PatientState()
        say(state, Polarity.PRESENT)
        view = FactView.from_fact(state.status_of(FEVER))
        with pytest.raises(ValidationError):
            view.polarity = "absent"


class TestOrientationView:
    def test_from_result(self):
        rules = parse_rules(
            {
                "rules": [
                    {
                        "id": "R1", "title": "fever", "category": "any", "priority": 2,
                        "outcome": "RAPID_MEDICAL_ASSESSMENT",
                        "condition": {"fact": FEVER, "is": "present"},
                        "sources": [{"title": "t", "publisher": "p",
                                     "url": "https://example.org"}],
                    }
                ]
            }
        )
        view = OrientationView.from_result(
            assess(PatientState(), rules, datetime(2026, 11, 24))
        )
        assert view.level == "INSUFFICIENT_INFORMATION"
        assert not view.is_final
        assert view.missing_concepts == [FEVER]
        assert view.explanation[0] == "Orientation: INSUFFICIENT_INFORMATION"


class TestResponses:
    def test_state_response_serializes_to_json(self):
        state = PatientState()
        say(state, Polarity.PRESENT)
        response = InterviewStateResponse(
            interview_id=uuid4(),
            status=InterviewStatus.IN_PROGRESS,
            turn_count=1,
            facts=[FactView.from_fact(f) for f in state.facts().values()],
        )
        payload = response.model_dump(mode="json")
        assert payload["status"] == "in_progress"
        assert payload["facts"][0]["code"] == FEVER
        assert InterviewStateResponse.model_validate(payload) == response

    def test_negative_turn_index_is_rejected(self):
        with pytest.raises(ValidationError):
            InterviewResponse(
                interview_id=uuid4(), status=InterviewStatus.IN_PROGRESS, turn_index=-1
            )

    def test_finished_interview_has_no_next_question(self):
        response = InterviewResponse(
            interview_id=uuid4(), status=InterviewStatus.COMPLETED, turn_index=7
        )
        assert response.assistant_message is None

    def test_error_codes_are_closed(self):
        with pytest.raises(ValidationError):
            ErrorResponse(code="teapot", message="?")
        assert ErrorResponse(code="interview_not_found", message="no such interview")

    def test_datetime_round_trip(self):
        created = datetime(2026, 11, 24, 14, 0, tzinfo=timezone.utc)
        response = StartInterviewResponse(
            interview_id=uuid4(), status=InterviewStatus.IN_PROGRESS,
            assistant_message="Qu'est-ce qui vous amène ?", created_at=created,
        )
        restored = StartInterviewResponse.model_validate_json(response.model_dump_json())
        assert restored.created_at == created
