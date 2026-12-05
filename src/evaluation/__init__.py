"""Evaluation harness (TV4) for Extractor, Generator, Verifier, and Agreement."""

from src.evaluation.adjudicator import (
    diff_annotations,
    freeze_test_manifest,
    resolve_adjudication,
    verify_frozen_test,
)
from src.evaluation.agreement import (
    compute_cohens_kappa,
    evaluate_extractive_agreement,
)
from src.evaluation.metrics import (
    VERIFIER_LABELS,
    evaluate_extractor,
    evaluate_generator,
    evaluate_verifier,
)

__all__ = [
    "VERIFIER_LABELS",
    "compute_cohens_kappa",
    "diff_annotations",
    "evaluate_extractive_agreement",
    "evaluate_extractor",
    "evaluate_generator",
    "evaluate_verifier",
    "freeze_test_manifest",
    "resolve_adjudication",
    "verify_frozen_test",
]
