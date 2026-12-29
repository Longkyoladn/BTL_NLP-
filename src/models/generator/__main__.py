"""CLI: prepare TV3 exports or infer a SummaryDraftV1 from a TV2 evidence bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import GeneratorConfig
from .dataset import prepare_dataset
from .infer import BartphoGenerator, GenerationError, load_tokenizer


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m src.models.generator")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "infer"):
        command = commands.add_parser(name)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--config", type=Path, default=Path("configs/generator/baseline.json"))
        if name == "prepare":
            command.add_argument("--evidence", choices=["gold", "baseline"], default="gold")
    from .training_data import EXPERIMENTS

    for name in ("audit", "train", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument(
            "--config", type=Path, default=Path("configs/generator/train_kaggle.json")
        )
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--experiment", choices=EXPERIMENTS, default="M3")
        command.add_argument("--development", action="store_true")
        command.add_argument("--pilot", action="store_true")
        if name == "audit":
            command.add_argument("--train-only", action="store_true")
            command.add_argument("--all-experiments", action="store_true")
        if name == "train":
            command.add_argument("--precision", choices=["fp32", "fp16", "bf16"])
            command.add_argument("--resume", nargs="?", const="last")
        if name == "predict":
            command.add_argument("--split", choices=["validation", "test"], default="validation")
            command.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command in {"audit", "train", "predict"}:
        from .train import TrainConfig, train_command
        from .training_data import audit_manifest

        try:
            if args.output.resolve() in {args.manifest.resolve(), args.config.resolve()}:
                parser.error("Output must differ from manifest and config")
            if args.command == "train":
                payload = train_command(
                    args.manifest,
                    args.config,
                    args.output,
                    args.experiment,
                    precision=args.precision,
                    resume=args.resume,
                    development=args.development,
                    pilot=args.pilot,
                )
            else:
                cfg = TrainConfig.model_validate_json(args.config.read_text("utf-8")).generator
                if args.command == "audit":
                    payload = audit_manifest(
                        args.manifest,
                        load_tokenizer(cfg),
                        cfg,
                        include_test=not (args.train_only or args.pilot),
                        experiments=EXPERIMENTS if args.all_experiments else (args.experiment,),
                        development=args.development,
                        pilot=args.pilot,
                    )
                    _write_json(args.output, payload)
                    print(json.dumps(payload, ensure_ascii=False))
                    return 0 if payload["ready"] else 2
                from .predict import predict_manifest

                cfg = GeneratorConfig.model_validate(
                    {
                        **cfg.model_dump(),
                        "model_name_or_path": str(args.checkpoint),
                        "revision": None,
                        "local_files_only": True,
                    }
                )
                payload = predict_manifest(
                    args.manifest,
                    cfg,
                    args.output,
                    args.experiment,
                    split=args.split,
                    development=args.development,
                    pilot=args.pilot,
                )
            print(json.dumps(payload, ensure_ascii=False))
            return 0
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            print(
                json.dumps({"status": "ERROR", "error": str(exc)}, ensure_ascii=False),
                file=sys.stderr,
            )
            return 1
    protected = {args.input.resolve(), args.config.resolve()}
    if args.output.resolve() in protected:
        parser.error("Output must differ from input and config")
    error_path = args.output.with_suffix(args.output.suffix + ".error.json")
    if error_path.resolve() in protected:
        parser.error("Error report must differ from input and config")
    try:
        config = GeneratorConfig.from_json(args.config)
        if args.command == "prepare":
            rows = prepare_dataset(
                args.input, load_tokenizer(config), config, evidence=args.evidence
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            print(json.dumps({"status": "PREPARED", "samples": len(rows)}, ensure_ascii=False))
        else:
            bundle = json.loads(args.input.read_text(encoding="utf-8"))
            draft = BartphoGenerator(config)(bundle)
            _write_json(args.output, draft)
            print(json.dumps({"status": "DRAFT", "output": str(args.output)}, ensure_ascii=False))
    except (GenerationError, ValueError, OSError) as exc:
        payload = (
            exc.to_dict()
            if isinstance(exc, GenerationError)
            else {"status": "ERROR", "stage": "generator", "error": str(exc)}
        )
        _write_json(error_path, payload)
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
