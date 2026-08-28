"""
Adaptive interview question selection.

Purpose
-------
Determine the next useful question based on the current PatientState.

Research relevance
------------------
This module is central to the main research question:

Can an adaptive LLM-based interview retrieve medically relevant information
using fewer questions than a fixed questionnaire?

Responsibilities
----------------
- Inspect PatientState.
- Identify relevant missing information.
- Avoid already answered questions.
- Avoid duplicated questions.
- Prioritize useful information.
- Produce a concise patient-friendly question.
- Preserve explicit uncertainty.

Possible future strategies
--------------------------
- LLM-based selection.
- Rule-guided selection.
- Priority-based selection.
- Information-gain-based selection.

Expected input
--------------
- PatientState.
- Previous questions.
- Consultation category.
- Possibly triggered rules.

Expected output
---------------
A representation of the next question.

Must NOT
--------
- Diagnose disease.
- Modify PatientState directly.
- Determine final medical orientation.
- Invent patient information.
- Access the database directly.

Evaluation
----------
Relevant metrics may include:

- Number of Questions.
- Information Recall.
- Question Efficiency.
- Critical Information Recall.

TODO
----
- Define question-selection interface.
- Define question history.
- Define prioritization strategy.
- Define stopping criterion.
- Define duplicate detection.
- Add tests.
"""
