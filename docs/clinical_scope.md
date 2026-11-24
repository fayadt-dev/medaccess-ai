Clinical Scope

Status

Preliminary.

Initial objective

The first prototype should intentionally cover a limited set of consultation
motives.

Potential categories:

- abdominal pain;
- chest pain;
- fever;
- headache;
- respiratory symptoms.

Medical validation

The definitive scope, relevant questions, critical information and
deterministic rules must be linked to reliable medical references.

No clinical rule should be treated as validated simply because an LLM
generated or suggested it.

TODO

- Select first consultation categories.
- Identify medical reference sources.
- Define relevant information per category.
- Define critical information.
- Define prototype limits.

Draft rule sources

The first draft of backend/src/rules/rulesets/rules.json cites these public
sources. Every rule is UNREVIEWED until a clinician checks it.

- NICE CG150, Headaches in over 12s: recommendation 1.1.1.
- NICE CG95, Recent-onset chest pain of suspected cardiac origin:
  recommendation 1.2.1.3 and emergency referral.
- NICE NG253, suspected sepsis: recommendation 1.5.2, table 1.
- NHS (nhs.uk) Stomach ache: "Call 999" and "urgent GP / NHS 111" lists.
- NHS (nhs.uk) Shortness of breath: "Call 999" and "NHS 111" lists.

Where a source gives no number ("severe", "a few days") or no urgency level,
the rule's rationale states the interpretation chosen so it can be reviewed.
