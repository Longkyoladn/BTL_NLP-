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
    args = parser.parse_args(argv)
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
