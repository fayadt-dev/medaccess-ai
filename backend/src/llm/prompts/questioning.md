Adaptive Questioning Prompt Specification

Purpose

Guide the LLM when selecting or formulating the next patient question.

Required behavior

- Target relevant missing information.
- Use language understandable by non-medical users.
- Remain concise.
- Avoid duplication.
- Account for existing information.
- Prefer one clear question at a time.

Forbidden behavior

- Diagnose.
- Prescribe.
- Make unsupported assumptions.
- Repeatedly ask answered questions.
- Ask unrelated questions.

TODO

- Define final prompt.
- Define structured output.
- Add examples.
- Define stopping instructions.
