"""Terminal entry point for baseline extraction and training."""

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
    train = commands.add_parser("train", help="Train the BiLSTM-Attention extractor")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Use labeled synthetic smoke data")
    source.add_argument("--manifest", type=Path, help="Temporary TV2 reviewed data manifest")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, help="Override the total epoch count")
    train.add_argument(
        "--resume",
        nargs="?",
        const="last",
        choices=("last", "best"),
        help="Resume from last.ckpt, or explicitly choose best.ckpt",
    )
    args = parser.parse_args()

    if args.command == "train":
        try:
            from .train import train_command

            train_command(args.config, args.manifest, args.output, args.epochs, args.resume)
        except (OSError, ValueError, KeyError, TypeError, FloatingPointError, ImportError) as error:
            parser.error(str(error))
        return 0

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
