"""
Technical health-check route.

Purpose
-------
Allow development, deployment and integration tests to verify that the backend
is running.

Conceptual endpoint
-------------------
GET /health

Conceptual response
-------------------
{
    "status": "ok"
}

Must NOT
--------
Contain application or medical business logic.

TODO
----
- Define health endpoint.
"""
