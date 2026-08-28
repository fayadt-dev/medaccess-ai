Summarization Prompt Specification

Purpose

Generate a concise pre-consultation summary from structured patient
information.

Required behavior

Clearly distinguish:

- confirmed facts;
- explicitly negative facts;
- uncertain facts;
- important missing information.

Forbidden behavior

- Invent facts.
- Diagnose.
- Prescribe.
- Convert UNKNOWN into NEGATIVE.
- Hide uncertainty.

TODO

- Define summary sections.
- Define output format.
- Add examples.
- Define grounding constraints.
