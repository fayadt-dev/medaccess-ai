Preliminary Module Ownership

Contributor A - LLM / NLP

Primary responsibility:

- backend/src/llm/client.py
- backend/src/llm/extraction/
- backend/src/llm/interview/
- backend/src/llm/summarization/
- backend/src/llm/prompts/
- evaluation/metrics/uncertainty_metrics.py
- evaluation/baselines/llm_baseline.py

Main focus:

- language understanding;
- information extraction;
- uncertainty preservation;
- adaptive interviewing;
- summarization;
- LLM evaluation.

Contributor B - Deterministic System / Evaluation

Primary responsibility:

- backend/src/core/models/
- backend/src/core/schemas/
- backend/src/rules/
- backend/src/orientation/
- backend/src/database/
- evaluation/metrics/information_metrics.py
- evaluation/metrics/efficiency_metrics.py
- evaluation/baselines/fixed_questionnaire.py

Main focus:

- structured patient representation;
- deterministic logic;
- rule execution;
- persistence;
- information metrics;
- baseline implementation.

Shared responsibility

- synthetic dataset design;
- medical scope;
- benchmark protocol;
- benchmark runner;
- safety tests;
- API integration;
- frontend;
- final experiments;
- error analysis;
- final documentation.

Development rule

Before adding a new module, verify whether its responsibility already belongs
to an existing module.
