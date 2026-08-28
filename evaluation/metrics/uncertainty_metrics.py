"""
Uncertainty and hallucination metrics.

Purpose
-------
Evaluate whether missing or uncertain information remains properly represented.

Planned metrics
---------------
- Hallucination Rate.
- False Certainty Rate.
- UNKNOWN Preservation.

Example failure
---------------
Ground truth:

    allergies = UNKNOWN

Prediction:

    allergies = NEGATIVE

This should contribute to False Certainty Rate.

TODO
----
- Formalize unsupported facts.
- Define Hallucination Rate.
- Define False Certainty Rate.
- Define UNKNOWN Preservation.
- Add tests.
"""
