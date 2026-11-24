Data

MedAccess AI initially uses synthetic patient cases.

schemas/

Formal data structures. patient_case.schema.json describes one synthetic case.
Its ground-truth facts use the same model as
backend/src/core/models/patient_state.py:

- each fact is a SNOMED CT code, a temporal context (current_episode or
  past_history) and optional identity qualifiers (site, laterality);
- it carries either a polarity (PRESENT / ABSENT, with ASSERTED or HEDGED
  certainty) or a no_data_reason (ASKED_UNKNOWN / REFUSED / NOT_APPLICABLE),
  never both;
- NOT_ASKED is not allowed in a case: it describes an interview, not a
  patient.

Cases are loaded and validated with evaluation/cases.py (load_case,
load_cases). See fixtures/ABD_001.json for a complete example.

synthetic/raw/

Automatically generated or unreviewed candidate cases.

These cases must not automatically be considered ground truth.

synthetic/annotated/

Reviewed and annotated synthetic cases.

synthetic/test/

Final evaluation cases.

The final test dataset should remain stable during final development.

fixtures/

Small deterministic examples used for automated tests.

Important

Real patient medical data should not be added to this repository during the
initial project.
