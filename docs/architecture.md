Architecture

Core principle

MedAccess AI separates probabilistic language understanding from deterministic
application logic.

High-level flow

Patient
    ->
Natural-language complaint
    ->
LLM extraction
    ->
Structured PatientState
    ->
Missing-information detection
    ->
Adaptive questioning
    ->
Deterministic rules
    ->
Pre-consultation summary

Probabilistic components

LLMs may be used for:

- language understanding;
- structured extraction;
- question formulation;
- summarization.

Deterministic components

Traditional software handles:

- patient-state representation;
- validation;
- medical rule execution;
- metrics;
- benchmark logic;
- persistence.

Main architectural constraint

The LLM must not become the implicit source of truth for every component.

Relevant information should pass through structured and inspectable state.
