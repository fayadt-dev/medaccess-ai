Extraction Prompt Specification

Purpose

Transform patient natural language into structured clinical information.

Required behavior

- Extract only information supported by patient statements.
- Preserve uncertainty.
- Distinguish UNKNOWN from NEGATIVE.
- Follow the PatientState representation.
- Return structured output.

Forbidden behavior

- Invent missing information.
- Infer a negative value because something was not mentioned.
- Diagnose the patient.
- Propose treatment.
- Determine medical orientation.

Important invariant

UNKNOWN != NEGATIVE

TODO

- Define final system prompt.
- Define structured-output schema.
- Add extraction examples.
- Add uncertainty examples.
- Add adversarial examples.
- Version prompt changes.
