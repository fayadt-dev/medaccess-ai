"""
Unconstrained LLM interview baseline.

Purpose
-------
Represent a simple conversational LLM approach.

Behavior
--------
The model receives conversation history and freely determines the next
question.

Should NOT use
--------------
- MedAccess structured question selection.
- Rule-guided questioning.
- Custom uncertainty strategy.
- Information-gain algorithms.

Research role
-------------
Measure whether the proposed hybrid architecture adds value beyond a simple
LLM chatbot.

TODO
----
- Define baseline prompt.
- Define stopping condition.
- Define conversation representation.
- Integrate with benchmark runner.
"""
