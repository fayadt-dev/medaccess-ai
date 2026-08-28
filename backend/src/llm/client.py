"""
LLM provider abstraction.

Purpose
-------
Provide a single interface between MedAccess AI and external LLM providers.

Responsibilities
----------------
- Send requests to the configured LLM.
- Handle model configuration.
- Handle timeouts.
- Handle retries.
- Expose token usage when available.
- Expose latency when available.
- Normalize provider responses.

Design objective
----------------
Other modules should not depend directly on a specific LLM provider.

Must NOT
--------
- Contain medical prompts.
- Modify PatientState.
- Generate interview logic.
- Apply medical rules.

TODO
----
- Define client interface.
- Select initial provider.
- Define structured-output support.
- Define retry strategy.
- Define error handling.
- Add token and cost tracking.
"""
