"""Unit tests for evaluation.cases and the patient case JSON schema."""

import copy
import json
from pathlib import Path

import pytest

from core.models.patient_state import (
    Certainty,
    FactKey,
    NoDataReason,
    Polarity,
    TemporalContext,
)
from evaluation.cases import CaseValidationError, load_case, load_cases, parse_case

FIXTURES = Path(__file__).resolve().parents[2] / "data" / "fixtures"


@pytest.fixture
def payload():
    return json.loads((FIXTURES / "ABD_001.json").read_text(encoding="utf-8"))


def fact(payload, code):
    return next(f for f in payload["ground_truth"] if f["code"] == code)


class TestFixture:
    def test_fixture_loads(self):
        case = load_case(FIXTURES / "ABD_001.json")
        assert case.case_id == "ABD_001"
        assert case.terminology_version == "2026-05-01"
        assert len(case.ground_truth) == 6

    def test_every_fixture_in_the_folder_is_valid(self):
        assert load_cases(FIXTURES)


class TestParsing:
    def test_fact_key_matches_patient_state_identity(self, payload):
        case = parse_case(payload)
        pain = next(f for f in case.ground_truth if f.code == "21522001")
        assert pain.key == FactKey(
            code="21522001",
            temporal_context=TemporalContext.CURRENT_EPISODE,
            qualifiers=(("site", "right_lower_quadrant"),),
        )

    def test_qualifiers_are_sorted_so_keys_are_stable(self, payload):
        fact(payload, "21522001")["qualifiers"] = {"site": "rlq", "laterality": "right"}
        case = parse_case(payload)
        pain = next(f for f in case.ground_truth if f.code == "21522001")
        assert pain.qualifiers == (("laterality", "right"), ("site", "rlq"))

    def test_certainty_defaults_to_asserted(self, payload):
        case = parse_case(payload)
        vomiting = next(f for f in case.ground_truth if f.code == "422400008")
        assert vomiting.certainty is Certainty.ASSERTED

    def test_hedged_certainty_is_kept(self, payload):
        case = parse_case(payload)
        nausea = next(f for f in case.ground_truth if f.code == "422587007")
        assert nausea.certainty is Certainty.HEDGED

    def test_absent_fact(self, payload):
        case = parse_case(payload)
        diarrhea = next(f for f in case.ground_truth if f.code == "62315008")
        assert diarrhea.polarity is Polarity.ABSENT

    def test_temporal_context(self, payload):
        case = parse_case(payload)
        allergy = next(f for f in case.ground_truth if f.code == "91936005")
        assert allergy.temporal_context is TemporalContext.PAST_HISTORY

    def test_no_data_fact_has_no_polarity_or_certainty(self, payload):
        payload["ground_truth"].append(
            {"code": "271807003", "no_data_reason": "ASKED_UNKNOWN"}
        )
        case = parse_case(payload)
        rash = case.ground_truth[-1]
        assert rash.no_data_reason is NoDataReason.ASKED_UNKNOWN
        assert rash.polarity is None and rash.certainty is None

    def test_critical_facts(self, payload):
        case = parse_case(payload)
        assert {f.code for f in case.critical_facts} == {
            "21522001", "386661006", "91936005"
        }

    def test_onset_range(self, payload):
        case = parse_case(payload)
        pain = next(f for f in case.ground_truth if f.code == "21522001")
        assert pain.onset_hours_ago == (12, 24)


class TestRejectedBySchema:
    """Each test breaks one rule and checks the case is refused."""

    def reject(self, payload, match=None):
        with pytest.raises(CaseValidationError, match=match):
            parse_case(payload)

    def test_polarity_and_no_data_reason_together(self, payload):
        fact(payload, "62315008")["no_data_reason"] = "REFUSED"
        self.reject(payload)

    def test_neither_polarity_nor_no_data_reason(self, payload):
        del fact(payload, "62315008")["polarity"]
        self.reject(payload)

    def test_no_data_reason_with_certainty(self, payload):
        payload["ground_truth"].append(
            {"code": "271807003", "no_data_reason": "REFUSED", "certainty": "HEDGED"}
        )
        self.reject(payload)

    def test_no_data_reason_with_attributes(self, payload):
        payload["ground_truth"].append(
            {
                "code": "271807003",
                "no_data_reason": "REFUSED",
                "attributes": {"severity": {"value": 3}},
            }
        )
        self.reject(payload)

    def test_not_asked_is_not_a_ground_truth(self, payload):
        """NOT_ASKED describes an interview, not a patient."""
        payload["ground_truth"].append({"code": "271807003", "no_data_reason": "NOT_ASKED"})
        self.reject(payload)

    def test_old_status_field(self, payload):
        payload["ground_truth"].append({"code": "271807003", "status": "KNOWN"})
        self.reject(payload)

    def test_non_snomed_code(self, payload):
        fact(payload, "62315008")["code"] = "diarrhea"
        self.reject(payload, match="code")

    def test_unknown_polarity(self, payload):
        fact(payload, "62315008")["polarity"] = "UNCERTAIN"
        self.reject(payload)

    def test_missing_terminology_version(self, payload):
        del payload["terminology"]["version"]
        self.reject(payload)

    def test_wrong_schema_version(self, payload):
        payload["schema_version"] = "0.1.0"
        self.reject(payload)

    def test_unknown_category(self, payload):
        payload["category"] = "back_pain"
        self.reject(payload)

    def test_malformed_case_id(self, payload):
        payload["case_id"] = "abd-1"
        self.reject(payload)

    def test_empty_ground_truth(self, payload):
        payload["ground_truth"] = []
        self.reject(payload)

    def test_unknown_field(self, payload):
        payload["extra"] = 1
        self.reject(payload)

    def test_error_message_names_the_source(self, payload):
        del payload["initial_statement"]
        with pytest.raises(CaseValidationError, match="my_case.json"):
            parse_case(payload, source="my_case.json")


class TestRejectedBySemanticChecks:
    def test_duplicate_fact_identity(self, payload):
        payload["ground_truth"].append(copy.deepcopy(fact(payload, "62315008")))
        with pytest.raises(CaseValidationError, match="share the identity"):
            parse_case(payload)

    def test_same_code_with_other_qualifiers_is_allowed(self, payload):
        other_site = copy.deepcopy(fact(payload, "21522001"))
        other_site["qualifiers"] = {"site": "epigastric"}
        payload["ground_truth"].append(other_site)
        assert parse_case(payload)

    def test_same_code_in_another_temporal_context_is_allowed(self, payload):
        past = copy.deepcopy(fact(payload, "62315008"))
        past["temporal_context"] = "past_history"
        payload["ground_truth"].append(past)
        assert parse_case(payload)

    def test_inverted_onset_range(self, payload):
        fact(payload, "21522001")["onset_hours_ago"] = {"min": 30, "max": 10}
        with pytest.raises(CaseValidationError, match="min exceeds max"):
            parse_case(payload)


class TestLoadingFiles:
    def test_invalid_json(self, tmp_path):
        bad = tmp_path / "BAD_001.json"
        bad.write_text("{ not json", encoding="utf-8")
        with pytest.raises(CaseValidationError, match="invalid JSON"):
            load_case(bad)

    def test_duplicate_case_ids_across_files(self, tmp_path, payload):
        for name in ("a.json", "b.json"):
            (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(CaseValidationError, match="duplicate case_id"):
            load_cases(tmp_path)

    def test_cases_are_sorted_by_id(self, tmp_path, payload):
        for case_id in ("ABD_002", "ABD_001"):
            payload["case_id"] = case_id
            (tmp_path / f"{case_id.lower()}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        assert [c.case_id for c in load_cases(tmp_path)] == ["ABD_001", "ABD_002"]
