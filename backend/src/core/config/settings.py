"""
Application configuration.

Purpose
-------
Centralize MedAccess AI configuration.

Responsibilities
----------------
- Execution environment.
- LLM provider and model.
- Database connection.
- API timeouts.
- Logging configuration.
- Development and test settings.

Security
--------
Secrets must be loaded from environment variables.

API keys, passwords and credentials must never be hard-coded.

Must NOT
--------
- Contain business logic.
- Contain prompts.
- Contain medical rules.

TODO
----
- Define configuration model.
- Load environment variables.
- Define development/test/production behavior.
- Validate required configuration.
"""
