"""
Pre-consultation summary generation.

Purpose
-------
Transform the final structured PatientState into a concise summary intended
for a healthcare professional.

Primary source
--------------
PatientState should be the primary factual source.

Responsibilities
----------------
Clearly distinguish:

- confirmed information;
- explicitly negative information;
- uncertain information;
- relevant missing information.

Safety requirement
------------------
The summary must not invent information.

If allergy status is UNKNOWN, the summary must not state:

    No known allergies.

Must NOT
--------
- Diagnose.
- Prescribe treatment.
- Add unsupported conclusions.
- Modify PatientState.
- Apply medical rules.

Evaluation
----------
Potential metrics:

- factual precision;
- information coverage;
- unsupported inference rate;
- compression ratio.

TODO
----
- Define summary structure.
- Define summary sections.
- Define grounding strategy.
- Define missing-information representation.
- Add tests.
"""
