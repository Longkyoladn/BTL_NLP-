"""CLI scoped exclusively to TV1; all generated corpus artifacts stay local."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from .annotation import prepare_annotation
from .dataset_importer import current_manifest, import_file
from .deduplication import find_duplicates
from .downloader import Downloader
from .manifest import atomic_write, digest, read_json, write_json, write_jsonl
from .source_registry import audit_huggingface
from .splitter import SPLITS, create_splits
from .statistics import dataset_statistics, eda_svg
from .validator import validate_record
from .versioning import load_version, run_preprocessing

LOGGER = logging.getLogger(__name__)


def write_analysis(
    root: Path, config: dict[str, Any], command: str, version: str | None, exploratory: bool
) -> None:
    directory, records, manifest = load_version(root, version)
    errors = {record["document_id"]: validate_record(record, root) for record in records}
    invalid = {key: value for key, value in errors.items() if value}
    report = {
        "records": len(records),
        "invalid": invalid,
        "passed": not invalid
        and not any(row["status"] == "failed" for row in manifest["outcomes"]),
    }
    if command in {"validate", "build"}:
        write_json(directory / "validation_report.json", report)
    duplicates = find_duplicates(records, **config.get("deduplication", {}))
    if command in {"deduplicate", "build", "split"}:
        write_json(directory / "duplicate_report.json", duplicates)
    if command in {"stats", "build"}:
        statistics = dataset_statistics(records, manifest)
        write_json(directory / "statistics.json", statistics)
        atomic_write(directory / "report_types.svg", eda_svg(statistics).encode("utf-8"))
    if command in {"prepare-annotation", "build"}:
        annotation = prepare_annotation(records, **config.get("annotation", {}))
        annotation_dir = directory / "annotation"
        write_jsonl(
            annotation_dir / "inputs.jsonl", annotation["annotation_inputs"], immutable=True
        )
        write_jsonl(
            annotation_dir / "manual_numbers.jsonl",
            annotation["manual_number_samples"],
            immutable=True,
        )
        write_json(annotation_dir / "summary.json", annotation["summary"], immutable=True)
    if command == "split" or command == "build" and not exploratory:
        if invalid:
            raise ValueError("SCHEMA_FAILURE: splitting blocked")
        eligible = [record for record in records if record.get("training_ready")]
        split = create_splits(eligible, duplicates, **config.get("split", {}))
        split_dir = directory / "splits" / digest(split)[:16]
        # Never replace an existing split or a frozen test artifact.
        write_json(split_dir / "split_manifest.json", split, immutable=True)
        for name in SPLITS:
            write_jsonl(
                split_dir / (name + ".jsonl"),
                [row for row in eligible if split["assignments"][row["document_id"]] == name],
                immutable=True,
            )
        write_json(split_dir / "leakage_report.json", split["leakage_report"], immutable=True)
        write_json(split_dir / "split_statistics.json", split["statistics"], immutable=True)
    elif command == "build" and exploratory:
        write_json(
            directory / "main_corpus_gate.json",
            {
                "status": "BLOCKED",
                "reason": "exploratory_mode_no_main_split",
                "eligible_records": sum(row["training_ready"] for row in records),
            },
        )
    if command in {"validate", "build"} and not report["passed"]:
        raise ValueError(f"Data validation failed; see {directory / 'validation_report.json'}")
    LOGGER.info("%s completed: %s", command, directory)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TV1 data CLI; no model/generator/verifier stages")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "audit-sources",
        "download",
        "import",
        "preprocess",
        "validate",
        "deduplicate",
        "split",
        "stats",
        "prepare-annotation",
        "build",
    ):
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", type=Path, default=Path("configs/data/pilot.json"))
        sub.add_argument("--root", type=Path, help="Override local data root")
        sub.add_argument("--version", help="Read an explicit processed data version")
        if name in {"download", "preprocess", "build"}:
            sub.add_argument("--limit", type=int, default=20)
        if name == "download":
            sub.add_argument("--dry-run", action="store_true")
        if name == "import":
            sub.add_argument("--file", type=Path, required=True)
            sub.add_argument("--metadata", type=Path, required=True)
            sub.add_argument("--source-id", required=True)
        if name == "build":
            sub.add_argument(
                "--exploratory",
                action="store_true",
                help="Produce local analyses without claiming main-corpus splits",
            )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = read_json(args.config)
        root = args.root or Path(config["root"])
        if args.command == "audit-sources":
            results = []
            for repo in (
                "HuuDong03uet/ViFinQA",
                "ngnquan/ViFinTab",
                "Zenng2812/vietnamese-financial-summary",
                "OpenHust/vietnamese-summarization",
            ):
                try:
                    results.append(audit_huggingface(repo))
                except Exception as error:
                    results.append({"repo": repo, "status": "unverified", "error": str(error)})
            write_json(root / "metadata/source_audit.json", results)
        elif args.command in {"import", "download"}:
            sources = {
                source["source_id"]: source for source in read_json(Path(config["sources_file"]))
            }
            if args.command == "import":
                source = sources[args.source_id]
                import_file(args.file, read_json(args.metadata), source, root)
            else:
                items = read_json(Path(config["items_file"]))
                if args.limit < 1:
                    raise ValueError("Limit must be positive")
                downloader = Downloader(root, **config.get("download", {}))
                existing = current_manifest(root)
                failures = 0
                # Limit is total desired items, not additional items on each rerun.
                for item in items[: args.limit]:
                    source = sources[item["source_id"]]
                    seen = [row for row in existing if row.get("source_id") == source["source_id"]]
                    prior = next(
                        (row for row in seen if row.get("source_url") == item["source_url"]), None
                    )
                    if prior:
                        from .dataset_importer import verify_raw

                        verify_raw(root, prior)
                        continue
                    if len(seen) >= source.get("max_documents", 100):
                        raise PermissionError("Source approval document cap reached")
                    if args.dry_run:
                        LOGGER.info(
                            "Would acquire source %s item %s",
                            item["source_id"],
                            item.get("company_id"),
                        )
                        continue
                    try:
                        row = downloader.download(item, source)
                        existing.append(row)
                    except (OSError, ValueError) as error:
                        LOGGER.error("Download failed: %s", error)
                        failures += 1
                if failures:
                    raise ValueError(f"{failures} downloads failed; inspect failure manifest")
        elif args.command in {"preprocess", "build"}:
            directory = run_preprocessing(root, config.get("preprocessing", {}), args.limit)
            LOGGER.info("Preprocessing artifacts: %s", directory)
            if args.command == "build":
                write_analysis(root, config, "build", directory.name, args.exploratory)
        else:
            write_analysis(root, config, args.command, args.version, False)
        return 0
    except Exception as error:
        LOGGER.error("%s: %s", type(error).__name__, error)
        return 1
