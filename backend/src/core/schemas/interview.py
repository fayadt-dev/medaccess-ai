"""
API schemas for the MedAccess AI interview system.

Purpose
-------
Define the data structures exchanged between the frontend and backend.

Expected future schemas
-----------------------
- StartInterviewRequest
- StartInterviewResponse
- PatientMessage
- InterviewResponse
- InterviewStateResponse
- InterviewSummaryResponse

Responsibilities
----------------
- Validate incoming API data.
- Define stable request/response contracts.
- Prevent malformed data from entering the application.
- Keep API representation separate from internal PatientState models.

Must NOT
--------
- Contain medical reasoning.
- Call the LLM.
- Access the database directly.
- Generate questions.
- Apply orientation rules.

Planned technology
------------------
Pydantic models will likely be used.

TODO
----
- Define interview creation schema.
- Define patient message schema.
- Define assistant response schema.
- Define interview summary schema.
- Define validation constraints.
"""
