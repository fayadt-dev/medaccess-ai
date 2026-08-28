"""
MedAccess AI benchmark orchestration.

Purpose
-------
Run the same evaluation dataset against every compared system.

Initial comparison
------------------
1. Fixed Questionnaire.
2. Unconstrained LLM.
3. MedAccess AI.

Responsibilities
----------------
- Load test cases.
- Run each system.
- Capture outputs.
- Compute metrics.
- Record configuration.
- Save raw results.
- Produce aggregate statistics.

Reproducibility
---------------
Each benchmark should identify:

- dataset version;
- code version;
- LLM model;
- prompt version;
- model parameters;
- execution date.

TODO
----
- Define common system interface.
- Define benchmark configuration.
- Define result format.
- Integrate metrics.
- Add reproducibility metadata.
"""
