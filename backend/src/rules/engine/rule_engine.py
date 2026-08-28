"""
Generic deterministic rule engine.

Purpose
-------
Evaluate explicitly defined rules against PatientState.

Responsibilities
----------------
- Load rule definitions.
- Evaluate conditions.
- Return triggered rules.
- Explain why a rule triggered.
- Handle UNKNOWN and UNCERTAIN values explicitly.

Design principle
----------------
The engine should be generic.

Medical rules should preferably live outside Python implementation code.

Must NOT
--------
- Generate rules using an LLM.
- Invent missing information.
- Generate questions.
- Search healthcare providers.

Medical validation
------------------
Medical rules must eventually be derived from reliable medical references.

TODO
----
- Define rule format.
- Define operators.
- Define UNKNOWN behavior.
- Define result structure.
- Define rule priority.
- Define rule loading.
- Add tests.
"""
