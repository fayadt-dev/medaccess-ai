"""
Interview HTTP routes.

Purpose
-------
Expose the pre-consultation workflow through an HTTP API.

Potential endpoints
-------------------
POST /interviews
POST /interviews/{id}/messages
GET  /interviews/{id}
GET  /interviews/{id}/summary

Responsibilities
----------------
- Validate requests.
- Call application services.
- Return API responses.
- Handle HTTP errors.

Design principle
----------------
Routes should remain thin.

Must NOT
--------
- Contain prompts.
- Implement extraction.
- Implement medical rules.
- Compute evaluation metrics.

TODO
----
- Define endpoints.
- Define request/response schemas.
- Define error codes.
- Define interview lifecycle.
"""
