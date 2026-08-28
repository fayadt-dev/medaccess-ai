"""
Patient state representation for MedAccess AI.

Purpose
-------
This module defines the internal representation of all patient information
collected during a pre-consultation interview.

It is one of the core components of the project: LLM extraction, adaptive
questioning, deterministic rules, summarization and evaluation will all rely
on this representation.

Main responsibilities
---------------------
- Represent patient information in a structured format.
- Distinguish explicitly between:
    * KNOWN      : information explicitly provided and known.
    * NEGATIVE   : information explicitly denied by the patient.
    * UNKNOWN    : information that has not been provided.
    * UNCERTAIN  : information mentioned with insufficient certainty.
- Preserve the source of collected information when useful.
- Allow deterministic updates of the patient state.
- Provide a common representation shared by the LLM and rule-based modules.

Example
-------
A patient saying:

    "I have abdominal pain and I don't think I have a fever."

could conceptually produce:

    abdominal_pain = KNOWN
    fever = UNCERTAIN

If fever was never discussed, it should remain:

    fever = UNKNOWN

Important invariant
-------------------
Absence of information MUST NOT be interpreted as negative information.

UNKNOWN != NEGATIVE

For example:

    Patient never mentions allergies
        -> allergy_status = UNKNOWN

and NOT:

    allergy_status = NEGATIVE

Must NOT
--------
This module must not:

- call an LLM;
- generate interview questions;
- perform medical diagnosis;
- determine medical orientation;
- call external APIs;
- contain medical decision rules.

This module should remain deterministic and independent from external
services.

Planned implementation
----------------------
The final implementation will likely contain:

- an enum representing information status;
- a generic structure for a clinical fact;
- a PatientState model;
- deterministic methods for updating patient information;
- validation rules preventing inconsistent states.

The exact data model is still to be defined and will be validated before
implementation.
"""

# TODO:
# Define InformationStatus enum:
# KNOWN / NEGATIVE / UNKNOWN / UNCERTAIN

# TODO:
# Define the structure used to represent one clinical information item.

# TODO:
# Define PatientState.

# TODO:
# Add deterministic state-update methods.

# TODO:
# Add validation preventing contradictory states.
