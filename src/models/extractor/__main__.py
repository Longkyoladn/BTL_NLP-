"""Terminal entry point for extraction, training and validation."""

import argparse
import json
import sys
from io import TextIOWrapper
from pathlib import Path

from .baselines import score_baseline
from .evidence import build_evidence_bundle
from .records import load_document
from .selection import select_sentences


def _validate_output_paths(outputs: list[Path | None], inputs: list[Path | None]) -> None:
    reserved = [path for path in inputs if path is not None]
    for output in outputs:
        if output is None:
            continue
        if any(
            output.resolve() == path.resolve()
            or (output.exists() and path.exists() and output.samefile(path))
            for path in reserved
        ):
            raise ValueError("Output paths must be distinct from inputs and each other")
        reserved.append(output)


def main() -> int:
    parser = argparse.ArgumentParser(description="TV2 financial-report evidence extractor")
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline", help="Extract evidence from a DocumentRecordV1 JSON")
    baseline.add_argument("input", type=Path)
    baseline.add_argument("--config", type=Path, default=Path("configs/extractor/baseline.json"))
    baseline.add_argument("--method", choices=("lead-k", "textrank"))
    baseline.add_argument("--top-k", type=int)
    baseline.add_argument("--token-budget", type=int)
    oracle = commands.add_parser("oracle", help="Generate extractive labels for a Silver example")
    oracle.add_argument("input", type=Path, help="DocumentRecordV1 JSON")
    oracle.add_argument(
        "annotation", type=Path, help="JSON with document_id, gold_summary and facts"
    )
    oracle.add_argument("--token-budget", type=int, default=1024)
    oracle.add_argument(
        "--tokenizer", default="vinai/bartpho-syllable", help="BARTpho name or path"
    )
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
    infer = commands.add_parser("infer", help="Extract evidence with a BiLSTM checkpoint")
    infer.add_argument("input", type=Path)
    evaluate = commands.add_parser("evaluate", help="Compare the three methods on validation")
    eval_source = evaluate.add_mutually_exclusive_group(required=True)
    eval_source.add_argument("--synthetic", action="store_true")
    eval_source.add_argument("--manifest", type=Path)
    evaluate.add_argument("--csv", type=Path)
    evaluate.add_argument("--textrank-neighbors", type=int, default=8)
    for command in (infer, evaluate):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        command.add_argument("--batch-size", type=int, default=4)
        command.add_argument("--top-k", type=int, default=5)
        command.add_argument("--token-budget", type=int, default=120)
        command.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.command == "oracle":
        from .oracle import greedy_oracle

        try:
            document = load_document(args.input)
            annotation = json.loads(args.annotation.read_text(encoding="utf-8"))
            if annotation["document_id"] != document["document_id"]:
                raise ValueError("Annotation and source document_id must match")
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
            report = greedy_oracle(
                document,
                annotation["gold_summary"],
                [fact for fact in annotation["facts"] if fact["value"] not in ("", None)],
                count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=True)),
                token_budget=args.token_budget,
            )
            report["tokenizer"] = args.tokenizer
        except (ImportError, OSError, ValueError, TypeError, KeyError) as error:
            parser.error(str(error))
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report["status"] == "OK" else 3

    if args.command in ("infer", "evaluate"):
        try:
            if args.command == "infer":
                _validate_output_paths([args.output], [args.input, args.checkpoint])
            else:
                _validate_output_paths([args.output, args.csv], [args.manifest, args.checkpoint])
            from .infer import ExtractorInference

            extractor = ExtractorInference(args.checkpoint, args.device)
            if args.command == "infer":
                report = extractor.extract(
                    load_document(args.input),
                    top_k=args.top_k,
                    token_budget=args.token_budget,
                    batch_size=args.batch_size,
                )
            else:
                from .evaluate import compare, load_validation_examples, write_csv

                report = compare(
                    load_validation_examples(args.manifest),
                    extractor,
                    top_k=args.top_k,
                    token_budget=args.token_budget,
                    batch_size=args.batch_size,
                    neighbors=args.textrank_neighbors,
                )
                report["data_mode"] = "synthetic" if args.synthetic else "reviewed_validation"
                if args.csv is not None:
                    write_csv(args.csv, report)
            encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            if args.output is None:
                print(encoded)
            else:
                args.output.write_text(encoded + "\n", encoding="utf-8")
        except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
            parser.error(str(error))
        return 3 if report.get("status") == "NO_EVIDENCE" else 0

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
        method, scores = score_baseline(
            method, sentences, config["textrank_neighbors"] if method == "textrank" else 8
        )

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
    # The CLI emits UTF-8 JSON even when a redirected stream uses a legacy encoding.
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
