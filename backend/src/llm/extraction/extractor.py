"""
Clinical information extraction module.

Purpose
-------
This module will be responsible for transforming a patient's natural-language
message into structured clinical information compatible with PatientState.

Example input
-------------
    "I've had pain in the lower right side of my stomach since yesterday."

Expected conceptual output
--------------------------
    {
        "abdominal_pain": {
            "status": "KNOWN",
            "location": "right_lower_quadrant",
            "duration": "1 day"
        }
    }

Responsibilities
----------------
- Receive patient natural-language messages.
- Identify clinically relevant information explicitly present in the message.
- Convert extracted information into the project's structured representation.
- Preserve uncertainty expressed by the patient.
- Distinguish explicit negative information from missing information.
- Return information that can later be merged into PatientState.
- Eventually provide traceability between extracted facts and their source text.

Core invariant
--------------
The extractor must never transform absence of information into negative
information.

Example:

    Patient:
        "I have abdominal pain."

    Correct:
        fever = UNKNOWN

    Incorrect:
        fever = NEGATIVE

Uncertainty example
-------------------
    Patient:
        "I think I might have a slight fever."

The extractor should preserve uncertainty rather than convert the statement
into a fully confirmed fact.

Input
-----
Planned inputs may include:

- current patient message;
- optional conversation context;
- current PatientState.

The exact interface is still to be defined.

Output
------
The module should eventually return structured extracted facts.

The output format must be compatible with the representation defined in:

    backend/src/core/models/patient_state.py

Must NOT
--------
This module must not:

- decide which question should be asked next;
- determine whether the patient requires emergency care;
- apply medical orientation rules;
- directly modify the database;
- generate the final consultation summary;
- silently infer facts that are not supported by patient statements.

LLM usage
---------
This module will likely use an LLM through:

    backend/src/llm/client.py

It must not directly depend on a specific external LLM provider.

Evaluation
----------
The extraction module will later be evaluated using metrics such as:

- Information Precision;
- Information Recall;
- Hallucination Rate;
- False Certainty Rate;
- UNKNOWN Preservation.

TODO
----
- Define the extractor input contract.
- Define the extractor output contract.
- Define how extracted facts reference their source text.
- Define how confidence / uncertainty should be represented.
- Define the structured-output schema used by the LLM.
- Define merge behavior with an existing PatientState.
- Add extraction-specific tests.
"""
