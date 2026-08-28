"""
Healthcare provider retrieval service.

Status
------
Later-phase module.

Purpose
-------
Retrieve healthcare resources from external APIs.

Possible resources
------------------
- general practitioners;
- medical centers;
- pharmacies;
- nursing services;
- emergency facilities;
- teleconsultation services.

Responsibilities
----------------
- Query external sources.
- Normalize responses.
- Return a common provider representation.

Must NOT
--------
- Determine medical orientation.
- Rank providers.
- Diagnose patients.

TODO
----
- Identify reliable provider APIs.
- Define provider model.
- Define search interface.
- Define API error handling.
"""
