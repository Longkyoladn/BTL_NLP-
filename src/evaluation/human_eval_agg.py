"""Blind human evaluation aggregator and regression gate for TV4."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

EVAL_AXES: list[str] = [
    "factuality",
    "completeness",
    "coherence",
    "analytical_utility",
]


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return round(mean, 4), round(math.sqrt(var), 4)


def aggregate_blind_evaluations(
    score_sheets: list[dict[str, Any]],
    mapping_key: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Unblind System_A/B/C scores using mapping_key and compute mean/std per system."""
    system_scores: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {axis: [] for axis in EVAL_AXES}
    )
    evaluator_pairs: dict[str, dict[tuple[str, str], list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for sheet in score_sheets:
        for entry in sheet.get("scores", []):
            report_id = entry["report_id"]
            blind_id = entry["blind_id"]
            if report_id not in mapping_key or blind_id not in mapping_key[report_id]:
                raise ValueError(
                    f"Missing mapping_key for report_id={report_id!r}, blind_id={blind_id!r}."
                )
            real_system = mapping_key[report_id][blind_id]

            for axis in EVAL_AXES:
                score = entry[axis]
                if not isinstance(score, (int, float)) or score < 1 or score > 5:
                    raise ValueError(
                        f"Score for {axis} must be in [1, 5], got {score!r}."
                    )
                system_scores[real_system][axis].append(float(score))
                evaluator_pairs[axis][(report_id, blind_id)].append(int(score))

    summary: dict[str, dict[str, Any]] = {}
    for system, axes_dict in system_scores.items():
        sys_res: dict[str, Any] = {}
        all_vals: list[float] = []
        for axis in EVAL_AXES:
            vals = axes_dict[axis]
            mean, std = _mean_std(vals)
            sys_res[axis] = {"mean": mean, "std": std, "n": len(vals)}
            all_vals.extend(vals)
        overall_mean, overall_std = _mean_std(all_vals)
        sys_res["overall"] = {"mean": overall_mean, "std": overall_std}
        summary[system] = sys_res

    # Simple exact-match inter-evaluator agreement per axis
    agreement: dict[str, float] = {}
    for axis in EVAL_AXES:
        items = list(evaluator_pairs[axis].values())
        multi = [vals for vals in items if len(vals) >= 2]
        if not multi:
            agreement[axis] = 1.0
        else:
            exact = sum(1 for vals in multi if len(set(vals)) == 1)
            agreement[axis] = round(exact / len(multi), 4)

    return {"systems": summary, "inter_evaluator_agreement": agreement}


def check_regression_gate(
    current_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
    regression_budget: Optional[dict[str, float]] = None,
    gold_30_pass_rate: float = 1.0,
    min_number_precision: float = 0.90,
) -> dict[str, Any]:
    """Check current pipeline metrics against baseline and regression budget."""
    budget = regression_budget or {
        "number_precision": 0.01,
        "format_compliance_rate": 0.02,
        "rougeL": 0.02,
        "bertscore_f1": 0.02,
    }
    violations: list[str] = []

    if gold_30_pass_rate < 1.0:
        violations.append(
            f"gold_30_pass_rate={gold_30_pass_rate} < 1.0 (must be 100% pass)."
        )

    cur_num_prec = current_metrics.get("number_precision", 0.0)
    if cur_num_prec < min_number_precision:
        violations.append(
            f"number_precision={cur_num_prec} < min_number_precision={min_number_precision}."
        )

    for metric, max_drop in budget.items():
        if metric in current_metrics and metric in baseline_metrics:
            drop = baseline_metrics[metric] - current_metrics[metric]
            if drop > max_drop:
                violations.append(
                    f"{metric} dropped by {drop:.4f} (allowed <= {max_drop:.4f}): "
                    f"current={current_metrics[metric]}, baseline={baseline_metrics[metric]}."
                )

    return {
        "status": "PASSED" if not violations else "FAILED",
        "violations": violations,
    }


def format_human_eval_markdown(agg_result: dict[str, Any]) -> str:
    """Format unblinded human evaluation results as a Markdown table."""
    lines = [
        "# Kết quả Đánh giá Thủ công Ẩn danh (Blind Human Evaluation)",
        "",
        "| Hệ thống | Factuality | Completeness | Coherence | Analytical Utility | Overall |",
        "|---|---|---|---|---|---|",
    ]
    for system, data in agg_result.get("systems", {}).items():
        cols = [
            f"{data[ax]['mean']} ± {data[ax]['std']}" for ax in EVAL_AXES
        ]
        ov = f"{data['overall']['mean']} ± {data['overall']['std']}"
        lines.append(f"| {system} | {' | '.join(cols)} | {ov} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TV4 Blind Human Eval Aggregator")
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    agg = aggregate_blind_evaluations(scores, mapping)
    md = format_human_eval_markdown(agg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
