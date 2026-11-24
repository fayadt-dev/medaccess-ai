"""
Fixed-questionnaire baseline.

A deterministic reference system: every patient of a category gets the same
questions in the same order, whatever they answered before. It is what the
adaptive interview has to beat on information collected per question.

Behaviour
---------
- Questions come from evaluation/baselines/questionnaires.json, one ordered
  list per consultation category.
- `next_question(state)` returns the first item not yet asked, according to
  the PatientState question log. It deliberately ignores the facts already
  collected: a symptom the patient volunteered is still asked about, as on a
  paper form.
- Stopping: after the last item, or after `max_questions` if set.

Must NOT: use adaptive MedAccess question selection or an LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from core.models.patient_state import AskedQuestion, PatientState

QUESTIONNAIRES_FILE = Path(__file__).with_name("questionnaires.json")


class QuestionnaireError(ValueError):
    """The questionnaire file is malformed."""


@dataclass(frozen=True)
class QuestionItem:
    code: str
    display: str
    wording: dict[str, str]

    def text(self, language: str) -> str:
        return self.wording.get(language) or self.wording["en"]


class FixedQuestionnaire:
    def __init__(self, items: tuple[QuestionItem, ...], max_questions: int | None = None):
        if max_questions is not None and max_questions < 0:
            raise ValueError("max_questions must be positive")
        self.items = items
        self.max_questions = max_questions

    def next_question(self, state: PatientState) -> QuestionItem | None:
        """The next item to ask, or None when the questionnaire is over."""
        if self.max_questions is not None and len(state.questions) >= self.max_questions:
            return None
        for item in self.items:
            if not state.was_asked(item.code):
                return item
        return None

    def record(self, state: PatientState, item: QuestionItem, turn_index: int,
               language: str = "fr") -> AskedQuestion:
        """Log that `item` was asked. The answer is extracted elsewhere."""
        question = AskedQuestion(item.code, turn_index, item.text(language))
        state.record_question(question)
        return question


def load_questionnaires(path: str | Path = QUESTIONNAIRES_FILE) -> dict[str, tuple[QuestionItem, ...]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    questionnaires: dict[str, tuple[QuestionItem, ...]] = {}
    for category, raw_items in payload["questionnaires"].items():
        items = []
        seen: set[str] = set()
        for raw in raw_items:
            code = raw.get("code", "")
            if not code.isdigit():
                raise QuestionnaireError(f"{category}: '{code}' is not a SNOMED code")
            if code in seen:
                raise QuestionnaireError(f"{category}: {code} is asked twice")
            if "en" not in raw.get("wording", {}):
                raise QuestionnaireError(f"{category}: {code} has no English wording")
            seen.add(code)
            items.append(QuestionItem(code, raw.get("display", ""), dict(raw["wording"])))
        if not items:
            raise QuestionnaireError(f"{category}: empty questionnaire")
        questionnaires[category] = tuple(items)
    return questionnaires


def for_category(category: str, max_questions: int | None = None,
                 path: str | Path = QUESTIONNAIRES_FILE) -> FixedQuestionnaire:
    questionnaires = load_questionnaires(path)
    if category not in questionnaires:
        raise QuestionnaireError(f"no questionnaire for category '{category}'")
    return FixedQuestionnaire(questionnaires[category], max_questions)
