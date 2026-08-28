"""
Healthcare resource ranking.

Status
------
Later-phase module.

Purpose
-------
Rank candidate healthcare resources according to explicit criteria.

Potential factors
-----------------
- service suitability;
- distance;
- travel time;
- availability.

Design principle
----------------
Medical suitability must take priority over simple geographic proximity.

Must NOT
--------
- Diagnose.
- Change medical orientation.
- Invent resource availability.

TODO
----
- Define ranking inputs.
- Define hard constraints.
- Define ranking score.
- Define explainability output.
"""
