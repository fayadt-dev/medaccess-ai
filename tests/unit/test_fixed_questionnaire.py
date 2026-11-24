"""Unit tests for evaluation.baselines.fixed_questionnaire."""

import json
from pathlib import Path

import pytest

from core.models.patient_state import (
    AskedQuestion,
    Assertion,
    Certainty,
    ConceptRef,
    PatientState,
    Polarity,
)
from evaluation.baselines.fixed_questionnaire import (
    FixedQuestionnaire,
    QuestionItem,
    QuestionnaireError,
    for_category,
    load_questionnaires,
)
from rules.engine.rule_engine import load_rules

RULES_FILE = Path(__file__).resolve().parents[2] / "backend/src/rules/rulesets/rules.json"
CATEGORIES = ("abdominal_pain", "chest_pain", "fever", "headache", "respiratory")


def item(code, en="question?", fr=None):
    wording = {"en": en} | ({"fr": fr} if fr else {})
    return QuestionItem(code, "", wording)


ITEMS = (item("100000001"), item("100000002"), item("100000003"))


def ask_all(questionnaire, state):
    asked = []
    while (question := questionnaire.next_question(state)) is not None:
        questionnaire.record(state, question, turn_index=len(asked))
        asked.append(question.code)
        assert len(asked) < 100, "questionnaire never stops"
    return asked


class TestBehaviour:
    def test_asks_every_item_in_order_then_stops(self):
        assert ask_all(FixedQuestionnaire(ITEMS), PatientState()) == [
            "100000001", "100000002", "100000003"
        ]

    def test_does_not_adapt_to_volunteered_information(self):
        """A symptom the patient already mentioned is still asked about."""
        state = PatientState()
        state.assert_fact(
            Assertion(
                concept=ConceptRef(code="100000001", system_version="2026-05-01"),
                seq=0, polarity=Polarity.PRESENT, certainty=Certainty.ASSERTED,
            )
        )
        assert FixedQuestionnaire(ITEMS).next_question(state).code == "100000001"

    def test_same_sequence_for_every_patient(self):
        first = ask_all(FixedQuestionnaire(ITEMS), PatientState())
        second = ask_all(FixedQuestionnaire(ITEMS), PatientState())
        assert first == second

    def test_max_questions(self):
        assert len(ask_all(FixedQuestionnaire(ITEMS, max_questions=2), PatientState())) == 2

    def test_max_questions_counts_every_logged_question(self):
        state = PatientState()
        state.record_question(AskedQuestion("999999999", 0, "other question"))
        assert ask_all(FixedQuestionnaire(ITEMS, max_questions=2), state) == ["100000001"]

    def test_negative_max_questions(self):
        with pytest.raises(ValueError):
            FixedQuestionnaire(ITEMS, max_questions=-1)

    def test_record_logs_the_question_in_the_state(self):
        state = PatientState()
        questionnaire = FixedQuestionnaire((item("100000001", en="Fever?", fr="Fièvre ?"),))
        questionnaire.record(state, questionnaire.next_question(state), 4, language="fr")
        assert state.was_asked("100000001")
        assert state.questions[0].wording == "Fièvre ?"
        assert state.questions[0].turn_index == 4

    def test_missing_language_falls_back_to_english(self):
        assert item("100000001", en="Fever?").text("fr") == "Fever?"


@pytest.fixture(scope="module")
def questionnaires():
    return load_questionnaires()


class TestShippedQuestionnaires:
    def test_one_questionnaire_per_category(self, questionnaires):
        assert set(questionnaires) == set(CATEGORIES)

    def test_every_item_is_worded_in_french_and_english(self, questionnaires):
        for items in questionnaires.values():
            for question in items:
                assert question.wording.get("fr") and question.wording.get("en")

    @pytest.mark.parametrize("category", CATEGORIES)
    def test_covers_every_concept_its_rules_need(self, questionnaires, category):
        """Both systems must be able to reach the information the rules use."""
        needed = set()
        for rule in load_rules(RULES_FILE).rules:
            if rule.applies_to(category):
                needed |= _codes(rule.condition)
        asked = {q.code for q in questionnaires[category]}
        assert needed <= asked, f"{category} misses {sorted(needed - asked)}"

    def test_for_category(self):
        assert for_category("headache").items[0].code == "25064002"

    def test_unknown_category(self):
        with pytest.raises(QuestionnaireError):
            for_category("back_pain")


class TestMalformedFiles:
    def write(self, tmp_path, questionnaires):
        path = tmp_path / "q.json"
        path.write_text(json.dumps({"questionnaires": questionnaires}), encoding="utf-8")
        return path

    def test_non_snomed_code(self, tmp_path):
        path = self.write(tmp_path, {"fever": [{"code": "fever", "wording": {"en": "?"}}]})
        with pytest.raises(QuestionnaireError, match="SNOMED"):
            load_questionnaires(path)

    def test_duplicate_question(self, tmp_path):
        entry = {"code": "386661006", "wording": {"en": "?"}}
        path = self.write(tmp_path, {"fever": [entry, entry]})
        with pytest.raises(QuestionnaireError, match="twice"):
            load_questionnaires(path)

    def test_missing_english(self, tmp_path):
        path = self.write(tmp_path, {"fever": [{"code": "386661006", "wording": {"fr": "?"}}]})
        with pytest.raises(QuestionnaireError, match="English"):
            load_questionnaires(path)

    def test_empty_questionnaire(self, tmp_path):
        with pytest.raises(QuestionnaireError, match="empty"):
            load_questionnaires(self.write(tmp_path, {"fever": []}))


def _codes(condition):
    if hasattr(condition, "parts"):
        return set().union(*(_codes(part) for part in condition.parts))
    return {condition.code}
