# MedAccess AI

> An LLM-assisted pre-consultation system exploring how adaptive questioning can improve medical information collection in areas with limited healthcare access.

**Status:** Early research prototype  
**Medical use:** Not intended for diagnosis or autonomous medical decision-making.

---

## Motivation

In areas with limited access to healthcare professionals, medical time is a scarce resource.

Part of a consultation is spent collecting and structuring information such as:

- symptoms
- duration and evolution
- associated symptoms
- medications
- allergies
- medical history
- relevant missing information

MedAccess AI explores whether part of this information-gathering process can be performed **before the consultation** using an adaptive LLM-based interview.

The objective is not to replace healthcare professionals, but to help them receive a more structured and complete patient history before the consultation, allowing more consultation time to be dedicated to medical reasoning and patient care.

---

## Research Question

> **Can an adaptive LLM-based pre-consultation system collect medically relevant information while reducing the number of questions required compared with a fixed questionnaire?**

A second research question focuses on reliability:

> **Can the system preserve uncertainty instead of inventing or assuming information that the patient never provided?**

The project therefore studies the trade-off between **information completeness** and **interaction cost**, while minimizing unsupported or incorrectly inferred information.

---

## Core Idea

The patient starts by describing their situation in natural language:

> "I've had stomach pain since yesterday. It's mostly on the lower right side and I vomited twice."

The system extracts this information into a structured patient state:

```text
abdominal pain (SNOMED 21522001)   PRESENT   asserted   site = right lower quadrant
vomiting       (SNOMED 422400008)  PRESENT   asserted   count = 2
fever          (SNOMED 386661006)  — nothing recorded: not asked yet
```

The system can then identify missing relevant information and decide which follow-up question should be asked next.

Instead of asking every patient the same predefined set of questions, the interview dynamically adapts to the information already collected.

---

## Explicit Uncertainty

A central principle of MedAccess AI is that each piece of information is
described along separate axes instead of a single status:

```text
polarity        PRESENT | ABSENT                 what the patient asserts
certainty       ASSERTED | HEDGED                how sure the patient sounds
no-data reason  NOT_ASKED | ASKED_UNKNOWN |      why there is no answer
                REFUSED | NOT_APPLICABLE
```

A fact carries either a polarity (with its certainty) or a no-data reason,
never both. If the patient never mentions fever, there is simply no fever fact,
which reads as *not asked* — it must never become *absent*.

Similarly, a statement such as:

> "I don't think I have a fever."

is recorded as `ABSENT, HEDGED`, which is not the same as:

> "I measured my temperature and it was 36.8°C."

Every statement is kept in an append-only log with its turn and verbatim
quote, so contradictions stay visible. See
`backend/src/core/models/patient_state.py` for the full model.

The system should preserve this uncertainty rather than silently turning assumptions into facts.

---

## Architecture

```text
Patient
   │
   ▼
Natural-language complaint
   │
   ▼
LLM structured extraction
   │
   ▼
Structured patient state
   │
   ├──────────────► Missing information detection
   │                         │
   │                         ▼
   │                Adaptive question selection
   │                         │
   │                         └──────────► Patient
   │
   ├──────────────► Deterministic rule engine
   │
   └──────────────► Pre-consultation summary
                              │
                              ▼
                     Healthcare professional
```

The architecture deliberately separates probabilistic language processing from deterministic logic.

### LLM responsibilities

The LLM is mainly responsible for:

* natural-language understanding;
* structured information extraction;
* interpretation of patient responses;
* adaptive question generation;
* conversation summarization.

### Deterministic responsibilities

Traditional software components are responsible for:

* patient-state management;
* constraints;
* critical rules;
* explicit uncertainty states;
* metrics;
* evaluation;
* reproducible logic.

The LLM is therefore **not intended to be the sole decision-making component**.

---

## Experimental Design

The project will initially compare three different approaches.

### 1. Fixed Questionnaire

Every patient receives approximately the same predefined sequence of questions.

This serves as the main baseline.

### 2. Unconstrained LLM

An LLM receives the conversation history and freely determines which question should be asked next.

This represents a simple conversational AI approach.

### 3. MedAccess AI

The proposed hybrid system combines:

```text
LLM
+
structured patient state
+
explicit uncertainty
+
adaptive questioning
+
deterministic rules
```

The objective is to determine whether this architecture provides measurable advantages over simpler approaches.

---

## Dataset

The initial evaluation will use **synthetic patient cases** with known ground truth.

Each case will contain a structured representation of the information that should be recoverable during the interview.

Example:

```json
{
  "case_id": "ABD_001",
  "category": "abdominal_pain",
  "terminology": { "system": "http://snomed.info/sct", "version": "2026-05-01" },
  "ground_truth": [
    { "code": "21522001", "display": "Abdominal pain", "polarity": "PRESENT",
      "qualifiers": { "site": "right_lower_quadrant" },
      "onset_hours_ago": { "min": 12, "max": 24 }, "critical": true },
    { "code": "422400008", "display": "Vomiting", "polarity": "PRESENT",
      "attributes": { "count": { "value": 2, "unit": null } } },
    { "code": "386661006", "display": "Fever", "polarity": "PRESENT",
      "attributes": { "temperature": { "value": 38.5, "unit": "Cel" } } },
    { "code": "62315008", "display": "Diarrhea", "polarity": "ABSENT" },
    { "code": "91936005", "display": "Allergy to penicillin",
      "temporal_context": "past_history", "polarity": "PRESENT", "critical": true }
  ]
}
```

Facts use the same model as the patient state, so the state produced by an
interview can be compared with the ground truth fact by fact. The full format
is defined in `data/schemas/patient_case.schema.json`.

A natural-language representation of the same case could be:

> "The pain started yesterday. At first it was everywhere, but now it's mostly on the lower right side. I vomited twice and my temperature was 38.5."

Because the underlying ground truth is known, the system output can be evaluated objectively.

---

## Evaluation Metrics

### Information Recall

Measures how much relevant information the system successfully collects.

$$
Recall =
\frac{\text{Relevant facts correctly collected}}
{\text{Relevant facts in ground truth}}
$$

A high recall means the system successfully retrieves most of the information considered relevant.

---

### Information Precision

Measures whether extracted information is actually supported by the patient conversation.

$$
Precision =
\frac{\text{Correctly extracted facts}}
{\text{All extracted facts}}
$$

A system with high recall but low precision may retrieve many useful facts while also introducing incorrect information.

---

### Hallucination Rate

Measures unsupported factual claims introduced by the system.

$$
HallucinationRate =
\frac{\text{Unsupported factual claims}}
{\text{Generated factual claims}}
$$

Example:

If allergies were never discussed and the system generates:

```text
No known allergies
```

this would count as an unsupported claim.

---

### Number of Questions

Measures the interaction cost of the interview.

$$
N_Q = \text{Number of questions asked}
$$

If two systems obtain similar information, the one requiring fewer questions may provide a more efficient interview.

---

### Question Efficiency

An initial efficiency metric is defined as:

$$
Efficiency =
\frac{Recall}{N_Q}
$$

[To validate] This metric is preliminary and may later be replaced by a weighted formulation accounting for the importance of different information.

---

### False Certainty Rate

Measures how often information that should remain unanswered (`NOT_ASKED`, `ASKED_UNKNOWN`) or hedged (`HEDGED`) is incorrectly converted into a definite statement.

This metric is particularly important because a medically relevant system should be capable of representing what it does **not know**.

---

### Critical Information Recall

Not all information has the same importance.

This metric measures the ability of the system to retrieve information considered particularly important:

$$
CriticalRecall =
\frac{\text{Critical facts correctly collected}}
{\text{Critical facts present}}
$$

[Medical validation required] The definition of critical information must be based on appropriate medical references.

---


## Initial Scope

The first prototype will intentionally cover a limited number of consultation motives rather than attempting to represent all of medicine.

Potential initial categories include:

* abdominal pain;
* chest pain;
* fever;
* headache;
* respiratory symptoms.

[To validate] The definitive medical scope and associated rules will depend on the medical references selected during development.

---

## Repository Structure

```text
medaccess-ai/
│
├── backend/       # API, LLM modules, rules and core logic
├── frontend/      # Patient and professional interfaces
├── data/          # Schemas and synthetic patient cases
├── evaluation/    # Metrics, baselines and benchmarks
├── experiments/   # Experimental configurations and results
├── tests/         # Unit, integration, safety and E2E tests
├── docs/          # Architecture and research documentation
└── scripts/       # Dataset and evaluation utilities
```

---

## Development

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

Tests marked `postgres` need a database and are skipped unless `DATABASE_URL`
is set. To run them locally:

```bash
cp .env.example .env
docker compose up -d db
export DATABASE_URL=postgresql://medaccess:medaccess@localhost:5432/medaccess
pytest
```

The CI runs the full suite, PostgreSQL included, on every pull request.

Workflow: one branch and one pull request per module, merged into `main` with
a squash merge once the tests pass.

---

## Roadmap

* [ ] Define patient-state schema
* [ ] Define initial medical scope
* [ ] Build synthetic patient dataset
* [ ] Implement structured LLM extraction
* [ ] Implement explicit uncertainty handling
* [ ] Build fixed-questionnaire baseline
* [ ] Build unconstrained LLM baseline
* [ ] Implement adaptive interview
* [ ] Implement deterministic rule engine
* [ ] Implement pre-consultation summary
* [ ] Build evaluation pipeline
* [ ] Build patient interface
* [ ] Build professional interface
* [ ] Run final benchmark
* [ ] Perform error analysis
* [ ] Document results and limitations

---

## Future Work

Possible future extensions include:

* healthcare resource search;
* geographical accessibility analysis;
* teleconsultation integration;
* multilingual interviews;
* speech-to-text interaction;
* FHIR integration;
* comparison of multiple LLMs;
* local or privacy-preserving models;
* information-gain-based question selection;
* evaluation with healthcare professionals.

These features are currently considered secondary to the main research question.

---

## Limitations

The initial system will primarily be evaluated using synthetic patient cases.

Strong performance on synthetic data would **not demonstrate clinical validity** or equivalent performance with real patients.

Potential limitations include:

* synthetic-data bias;
* LLM variability;
* prompt sensitivity;
* ambiguous patient language;
* incomplete patient information;
* incorrect information extraction;
* unsupported model inference;
* difficulty defining objective clinical ground truth;
* limited initial medical scope.

These limitations will be explicitly considered in the final evaluation.

---

## Disclaimer

MedAccess AI is an engineering and research prototype.

It is not a certified medical device and must not be used as a substitute for professional medical advice, diagnosis, treatment, or emergency services.

````
