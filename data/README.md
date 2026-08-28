Data

MedAccess AI initially uses synthetic patient cases.

schemas/

Formal data structures.

synthetic/raw/

Automatically generated or unreviewed candidate cases.

These cases must not automatically be considered ground truth.

synthetic/annotated/

Reviewed and annotated synthetic cases.

synthetic/test/

Final evaluation cases.

The final test dataset should remain stable during final development.

fixtures/

Small deterministic examples used for automated tests.

Important

Real patient medical data should not be added to this repository during the
initial project.
