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
from src.evaluation.human_eval_agg import (
    aggregate_blind_evaluations,
    check_regression_gate,
    format_human_eval_markdown,
)
from src.evaluation.metrics import (
    VERIFIER_LABELS,
    evaluate_extractor,
    evaluate_generator,
    evaluate_verifier,
)
from src.evaluation.probes import (
    attribute_verification_errors,
    build_diagnostic_probe_report,
    build_noisy_bundles,
    build_perturbed_bundles,
    evaluate_information_bottleneck,
    evaluate_perturbation_faithfulness,
    summarize_noise_sensitivity,
)

__all__ = [
    "VERIFIER_LABELS",
    "aggregate_blind_evaluations",
    "analyze_error_breakdown",
    "attribute_verification_errors",
    "build_diagnostic_probe_report",
    "build_noisy_bundles",
    "build_perturbed_bundles",
    "check_regression_gate",
    "compute_cohens_kappa",
    "diff_annotations",
    "evaluate_extractive_agreement",
    "evaluate_extractor",
    "evaluate_generator",
    "evaluate_information_bottleneck",
    "evaluate_perturbation_faithfulness",
    "evaluate_verifier",
    "evaluate_with_retry",
    "format_ablation_markdown",
    "format_human_eval_markdown",
    "freeze_test_manifest",
    "resolve_adjudication",
    "run_ablation_comparison",
    "summarize_noise_sensitivity",
    "verify_frozen_test",
]
