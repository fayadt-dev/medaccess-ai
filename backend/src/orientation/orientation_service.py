"""
Medical orientation orchestration layer.

Purpose
-------
Combine PatientState and deterministic rule results into an orientation signal.

Possible conceptual outputs
---------------------------
Examples only:

- INSUFFICIENT_INFORMATION
- STANDARD_CONSULTATION
- RAPID_MEDICAL_ASSESSMENT
- EMERGENCY_EVALUATION

These categories are not yet medically validated.

Responsibilities
----------------
- Consume PatientState.
- Consume triggered rules.
- Handle insufficient information.
- Produce an explainable orientation result.

Must NOT
--------
- Depend exclusively on free-form LLM reasoning.
- Ignore UNKNOWN information.
- Diagnose.
- Prescribe treatment.

TODO
----
- Define orientation result model.
- Define rule-to-orientation mapping.
- Define insufficient-information behavior.
- Define explainability format.
- Add tests.
"""
