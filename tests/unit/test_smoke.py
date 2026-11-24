"""Checks that the test tooling and import paths are wired correctly."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "core.models.patient_state",
        "rules.engine.rule_engine",
        "evaluation.metrics.information_metrics",
    ],
)
def test_backend_and_evaluation_modules_are_importable(module):
    importlib.import_module(module)
