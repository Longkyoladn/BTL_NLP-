"""Terminal entry point for the baseline extractor."""

import argparse
import json
from pathlib import Path

from .baselines import lead_k_scores, textrank_scores
from .evidence import build_evidence_bundle
from .records import load_document
from .selection import select_sentences


def main() -> int:
    parser = argparse.ArgumentParser(description="TV2 financial-report evidence extractor")
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="Extract evidence from a DocumentRecordV1 JSON")
    baseline.add_argument("input", type=Path)
    baseline.add_argument("--config", type=Path, default=Path("configs/extractor/baseline.json"))
    baseline.add_argument("--method", choices=("lead-k", "textrank"))
    baseline.add_argument("--top-k", type=int)
    baseline.add_argument("--token-budget", type=int)
    args = parser.parse_args()

    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("Baseline config must be a JSON object")
        method = args.method or config["method"]
        if method not in ("lead-k", "textrank"):
            raise ValueError("method must be lead-k or textrank")

        document = load_document(args.input)
        sentences = document["sentences"]
        scores = None
        if method == "textrank":
            scores = textrank_scores(sentences, config["textrank_neighbors"])
        if scores is None:
            method = "lead-k"
            scores = lead_k_scores(sentences)

        selected, used = select_sentences(
            sentences,
            scores,
            top_k=config["top_k"] if args.top_k is None else args.top_k,
            token_budget=config["token_budget"] if args.token_budget is None else args.token_budget,
            min_salience=config["min_salience"],
        )
        bundle = build_evidence_bundle(document, selected, method=method, tokens_used=used)
        output = json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    print(output)
    return 0 if selected else 3


if __name__ == "__main__":
    raise SystemExit(main())
