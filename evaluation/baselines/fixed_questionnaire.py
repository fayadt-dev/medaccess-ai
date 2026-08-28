"""
Fixed-questionnaire baseline.

Purpose
-------
Provide a deterministic reference system.

Behavior
--------
Patients receive the same predefined or category-specific sequence of
questions regardless of their previous responses.

Research role
-------------
Evaluate whether adaptive questioning retrieves comparable or better
information using fewer questions.

Must NOT
--------
- Use adaptive MedAccess question selection.
- Dynamically optimize questions using an LLM.

TODO
----
- Define questionnaire format.
- Define question sets.
- Define stopping behavior.
- Integrate with benchmark runner.
"""
