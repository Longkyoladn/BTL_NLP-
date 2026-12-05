"""Evaluation harness (TV4) for Extractor, Generator, Verifier, and Agreement."""

from src.evaluation.ablation import (
    analyze_error_breakdown,
    evaluate_with_retry,
    format_ablation_markdown,
    run_ablation_comparison,
)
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
    "analyze_error_breakdown",
    "compute_cohens_kappa",
    "diff_annotations",
    "evaluate_extractive_agreement",
    "evaluate_extractor",
    "evaluate_generator",
    "evaluate_verifier",
    "evaluate_with_retry",
    "format_ablation_markdown",
    "freeze_test_manifest",
    "resolve_adjudication",
    "run_ablation_comparison",
    "verify_frozen_test",
]
