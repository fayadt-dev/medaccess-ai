"""
Persistence abstraction.

Purpose
-------
Provide an interface for storing and retrieving MedAccess AI data.

Potential stored entities
-------------------------
- interview sessions;
- messages;
- PatientState snapshots;
- generated questions;
- summaries;
- experiment metadata.

Design principle
----------------
Business logic should not depend directly on a specific database technology.

Must NOT
--------
- Contain medical reasoning.
- Generate questions.
- Call the LLM.
- Compute evaluation metrics.

TODO
----
- Define repository interface.
- Select persistence strategy.
- Define interview persistence.
- Define PatientState persistence.
- Add test repository.
"""
