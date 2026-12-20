"""Step 1: Download & build the 24 locked reports and generate human annotation packets.

Usage:
    python -m scripts.annotation.build_corpus_24
    python -m scripts.annotation.build_corpus_24 --root data/corpus-24 --skip-download
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from schemas.contracts import DocumentRecordV1Contract
from src.data.downloader import Downloader
from src.data.manifest import checksum, read_json, safe_path, write_json
from src.data.validator import validate_record
from src.models.extractor.training_data import _check_split_overlap
from src.preprocess.processor import process_document

DEFAULT_MANIFEST = Path("configs/data/corpus_24_manifest.json")
DEFAULT_SOURCES = Path("configs/data/sources.json")
DEFAULT_ROOT = Path("data/corpus-24")

KEY_SECTIONS = (
    "income_statement",
    "balance_sheet",
    "cash_flow_statement",
    "profit_change_explanation",
)

STARTER_METRICS = [
    ("revenue", "billion_VND", "Doanh thu thuần"),
    ("gross_profit", "billion_VND", "Lợi nhuận gộp"),
    ("net_profit", "billion_VND", "Lợi nhuận sau thuế"),
    ("gross_margin", "percent", "Biên lợi nhuận gộp"),
    ("net_margin", "percent", "Biên lợi nhuận ròng"),
    ("total_assets", "billion_VND", "Tổng tài sản"),
    ("total_liabilities", "billion_VND", "Tổng nợ phải trả"),
    ("total_debt", "billion_VND", "Tổng nợ vay (ngắn hạn + dài hạn)"),
    ("equity", "billion_VND", "Vốn chủ sở hữu"),
    ("cfo", "billion_VND", "Lưu chuyển tiền thuần từ HĐKD (CFO)"),
    ("inventory", "billion_VND", "Hàng tồn kho"),
    ("receivables", "billion_VND", "Khoản phải thu"),
    ("interest_expense", "billion_VND", "Chi phí lãi vay"),
]


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def _stage_snapshot(snapshot_src: Path, root: Path) -> dict[str, str]:
    rel = Path("metadata") / snapshot_src.name
    dst = root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or checksum(snapshot_src) != checksum(dst):
        shutil.copyfile(snapshot_src, dst)
    return {
        "relative_path": rel.as_posix(),
        "sha256": checksum(dst),
    }


def _find_cached_raw_row(root: Path, source_url: str) -> dict[str, Any] | None:
    manifest_path = root / "manifests/raw_index.json"
    if not manifest_path.is_file():
        return None
    index = read_json(manifest_path)
    return index.get(source_url)


def _save_raw_index(root: Path, index: dict[str, dict[str, Any]]) -> None:
    write_json(root / "manifests/raw_index.json", index)


def build_reading_guide(
    record: dict[str, Any], item: dict[str, Any], *, root: Path = DEFAULT_ROOT
) -> str:
    """Create a compact Markdown reading guide showing key financial tables and sentences."""
    lines = [
        f"# Gói đọc nhanh BCTC — `{item['sample_key']}`",
        "",
        f"- **Document ID:** `{record['document_id']}`",
        f"- **Doanh nghiệp:** `{item['company_id']}` ({item['sector']}) | **Split:** `{item['split']}`",
        f"- **Loại báo cáo:** `{item['report_type']}` | **Kỳ kết thúc:** `{item['period_end']}`",
        f"- **Tổng trang:** `{len(record['pages'])}` | **Tổng câu:** `{len(record['sentences'])}` | **Tổng bảng:** `{len(record['tables'])}`",
        f"- **Trạng thái xử lý:** `processing_status={record['processing_status']}`, `training_ready={record['training_ready']}`",
        "",
        "> **Hướng dẫn nhanh:** Chọn các `sentence_id` (`pN-sK`) và `cell_id` (`pN-tK-rR-cC`) làm bằng chứng trực tiếp,",
        "> điền vào file `annotation_template.json` cùng thư mục, sau đó kiểm tra bằng:",
        f'> `python -m scripts.annotation.validate_annotations --root "{root.as_posix()}" --annotation <file.json>`',
        "",
    ]

    # Section 1: Key financial statement pages overview
    key_pages = [p["page"] for p in record["pages"] if p.get("section_type") in KEY_SECTIONS]
    lines.append("## 1. Phân bố các trang báo cáo chính")
    lines.append("")
    if key_pages:
        for sec in KEY_SECTIONS:
            sec_pages = [p["page"] for p in record["pages"] if p.get("section_type") == sec]
            if sec_pages:
                preview = ", ".join(str(x) for x in sec_pages[:12])
                suffix = " ..." if len(sec_pages) > 12 else ""
                lines.append(f"- **`{sec}`:** trang {preview}{suffix}")
    else:
        lines.append("- Chưa nhận diện được tiêu đề mục chuẩn; xem trang đầu tiên bên dưới.")
    lines.append("")

    # Section 2: Representative financially-salient sentences (for TV2 sentence_id labels)
    lines.append("## 2. Câu tiêu biểu kèm `sentence_id` (dùng cho `gold_extractive_ids` TV2)")
    lines.append("")
    fin_keywords = (
        "doanh thu",
        "lợi nhuận",
        "tổng tài sản",
        "nợ phải trả",
        "vay và nợ",
        "vốn chủ sở hữu",
        "lưu chuyển tiền",
        "hàng tồn kho",
        "phải thu",
        "chi phí lãi vay",
        "biên lợi nhuận",
        "giải trình",
        "ý kiến kiểm toán",
    )
    salient_sentences = [
        s
        for s in record["sentences"]
        if len(s.get("text", "").strip()) >= 15
        and any(kw in s["text"].lower() for kw in fin_keywords)
    ]
    if not salient_sentences:
        salient_sentences = [s for s in record["sentences"] if len(s.get("text", "").strip()) >= 15]
    for s in salient_sentences[:60]:
        snippet = " ".join(s["text"].split())
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        lines.append(
            f"- `{s['sentence_id']}` (trang {s['page']}, `{s.get('section_type', 'unknown')}`): {snippet}"
        )
    lines.append("")

    # Section 3: Key parsed tables (prioritize first 20 pages where B01/B02/B03 reside)
    lines.append("## 3. Bảng trích xuất kèm `cell_id` (ưu tiên 20 trang đầu — B01/B02/B03)")
    lines.append("")
    early_tables = [t for t in record["tables"] if t.get("rows") and t["page"] <= 20]
    candidate_tables = early_tables or [t for t in record["tables"] if t.get("rows")]

    for table in candidate_tables[:8]:
        lines.append(
            f"### Bảng `{table['table_id']}` — Trang {table['page']} (`{table.get('section_type', 'unknown')}`, đơn vị thô: `{table.get('unit_raw')}`)"
        )
        lines.append("")
        rows = table.get("rows", [])[:25]
        for r_idx, row in enumerate(rows):
            rendered = []
            for c_idx, val in enumerate(row[:6]):
                clean = " ".join(str(val or "").split())
                if len(clean) > 60:
                    clean = clean[:57] + "..."
                cid = f"{table['table_id']}-r{r_idx}-c{c_idx}"
                rendered.append(f"`{cid}` {clean}" if c_idx > 0 and r_idx > 0 and clean else clean)
            lines.append("- " + " | ".join(rendered))
        if len(table.get("rows", [])) > 25:
            lines.append(f"- *(... còn {len(table['rows']) - 25} dòng trong bản JSON đầy đủ)*")
        lines.append("")

    return "\n".join(lines)


def build_annotation_template(
    record: dict[str, Any],
    item: dict[str, Any],
    *,
    annotator_role: str | None = None,
) -> dict[str, Any]:
    """Create a structured annotation JSON template matching TV2, TV3, and TV4 contracts."""
    period_code = f"{item['year']}-FY"
    template: dict[str, Any] = {
        "schema_version": "1",
        "sample_key": item["sample_key"],
        "split": item["split"],
        "document_id": record["document_id"],
        "company_id": item["company_id"],
        "period": period_code,
        "period_end": item["period_end"],
        "report_type": item["report_type"],
        "report_scope": item["report_scope"],
        "annotation_mode": item["annotation_mode"],
        "annotator": annotator_role or item.get("annotator") or item.get("annotator_a"),
        "reviewer": item.get("reviewer") or item.get("adjudicator"),
        "annotation_status": "unlabeled",
        "conflict": False,
        "conflict_notes": "",
        "gold_extractive_ids": [],
        "facts": [
            {
                "fact_id": f"f_{metric}_{item['year']}",
                "metric": metric,
                "value": "",
                "unit": unit,
                "period": period_code,
                "report_type": item["report_scope"],
                "evidence_ids": [],
                "formula": None,
                "note": label,
            }
            for metric, unit, label in STARTER_METRICS
        ],
        "gold_summary": {
            "business_results": "",
            "financial_position_and_cash_flow": "",
            "main_drivers": "",
            "risks_and_watch_items": "",
        },
    }
    return template


def build_corpus_24(
    *,
    manifest_path: Path = DEFAULT_MANIFEST,
    sources_path: Path = DEFAULT_SOURCES,
    root: Path = DEFAULT_ROOT,
    skip_download: bool = False,
    limit: int | None = None,
    interval: float = 0.5,
) -> dict[str, Any]:
    """Download, preprocess, validate, and build annotation packets for the 24-report corpus."""
    manifest = read_json(manifest_path)
    sources = read_json(sources_path)
    sources_by_id = {s["source_id"]: s for s in sources}
    v2 = manifest.get("corpus_major") == 2
    snapshot_info = _stage_snapshot(Path(manifest["snapshot_path"]), root)

    items = list(manifest["items"])
    if limit is not None:
        items = items[:limit]

    downloader = Downloader(root=root, interval=interval, timeout=40, retries=3)
    raw_index: dict[str, dict[str, Any]] = {}
    raw_index_path = root / "manifests/raw_index.json"
    if raw_index_path.is_file():
        raw_index = read_json(raw_index_path)

    records: list[dict[str, Any]] = []
    splits: dict[str, str] = {}
    manifest_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    fetched = reused = 0
    processed_count = schema_passes = 0

    for idx, item in enumerate(items, 1):
        sample_key = item["sample_key"]
        print(f"[{idx}/{len(items)}] Processing {sample_key} ({item['split']})...", flush=True)
        source_id = item.get("source_id", manifest["source_id"])
        source = sources_by_id[source_id]
        download_meta = {
            "source_id": source_id,
            "source_url": item["source_url"],
            "source_path": item["source_path"],
            "format": "text",
            "company_id": item["company_id"],
            "exchange": item["exchange"],
            "index_group": item["index_group"],
            "sector_type": item["sector_type"],
            "sector": item["sector"],
            "report_type": item["report_type"],
            "report_scope": item["report_scope"],
            "period_end": item["period_end"],
            "index_snapshot": snapshot_info,
            "number_locale": "vi",
            **({"leakage_group": item.get("leakage_group")} if v2 else {}),
        }
        try:
            cached = raw_index.get(item["source_url"])
            if cached is not None and safe_path(root, cached["relative_path"]).is_file():
                if v2 and cached.get("source_revision") != item["source_revision"]:
                    raise ValueError("Cached source revision mismatch")
                raw_row = {**cached, **download_meta}
                reused += 1
            elif skip_download:
                raise FileNotFoundError("No cached raw source for this item")
            else:
                raw_row = downloader.download(download_meta, source)
                raw_index[item["source_url"]] = raw_row
                _save_raw_index(root, raw_index)
                fetched += 1

            record = process_document(
                raw_row,
                root,
                {
                    "min_text_chars": 30,
                    "max_bad_ratio": 0.02,
                    "ocr_enabled": False,
                    **({"corpus_v2": True} if v2 else {}),
                },
            )
            processed_count += 1
            schema_errors = validate_record(record, root=root)
            DocumentRecordV1Contract.model_validate(record)
            if not schema_errors:
                schema_passes += 1

            rec_rel = Path("processed") / item["split"] / f"{sample_key}.json"
            # Generate human annotation packet
            packet_dir = root / "annotation_packets" / item["split"] / sample_key
            packet_dir.mkdir(parents=True, exist_ok=True)
            if v2:
                from src.data.corpus_v2 import fact_sheet, report_identity_errors

                schema_errors.extend(report_identity_errors(record))
                if schema_errors:
                    raise ValueError("; ".join(schema_errors))
                for existing in (
                    "annotation_template.json",
                    "annotator_a.json",
                    "annotator_b.json",
                ):
                    candidate = packet_dir / existing
                    if candidate.exists() and read_json(candidate) != build_annotation_template(
                        record, item
                    ):
                        raise ValueError("Existing packet has edits; use a new output root")
                sheet = fact_sheet(record)
                write_json(packet_dir / "fact_sheet.json", sheet)
            write_json(root / rec_rel, record)
            (packet_dir / "reading_guide.md").write_text(
                build_reading_guide(
                    record, item, root=Path("data/corpus-v2") if v2 else DEFAULT_ROOT
                ),
                encoding="utf-8",
            )
            if item["annotation_mode"] == "double_blind":
                write_json(
                    packet_dir / "annotator_a.json",
                    build_annotation_template(record, item, annotator_role=item.get("annotator_a")),
                    immutable=v2,
                )
                write_json(
                    packet_dir / "annotator_b.json",
                    build_annotation_template(record, item, annotator_role=item.get("annotator_b")),
                    immutable=v2,
                )
            else:
                write_json(
                    packet_dir / "annotation_template.json",
                    build_annotation_template(record, item, annotator_role=item.get("annotator")),
                    immutable=v2,
                )

            records.append(record)
            splits[record["document_id"]] = item["split"]
            manifest_rows.append(
                {
                    "sample_key": sample_key,
                    "split": item["split"],
                    "company_id": item["company_id"],
                    "year": item["year"],
                    "document_id": record["document_id"],
                    "record_path": rec_rel.as_posix(),
                    "packet_dir": (
                        Path("annotation_packets") / item["split"] / sample_key
                    ).as_posix(),
                    "annotation_mode": item["annotation_mode"],
                    "processing_status": record["processing_status"],
                    "corpus_status": record["corpus_status"],
                    "training_ready": record["training_ready"],
                    "pages": len(record["pages"]),
                    "sentences": len(record["sentences"]),
                    "tables": len(record["tables"]),
                    "quality_warnings": record["quality_warnings"],
                    "schema_errors": schema_errors,
                    **(
                        {
                            "sha256": checksum(root / rec_rel),
                            "fact_sheet": sheet["counts"],
                            "primary_sections": sheet["resolved_primary_sections"],
                            "resolved_metrics": sheet["resolved_metrics"],
                            "note_sentence_count": len(sheet["note_sentence_ids"]),
                        }
                        if v2
                        else {}
                    ),
                }
            )
        except Exception as exc:
            failures.append({"sample_key": sample_key, "error": f"{type(exc).__name__}: {exc}"})

    # Verify strict 0-leakage across train / validation / test splits
    leakage_status = "clean"
    leakage_error: str | None = None
    try:
        if len(records) >= 2:
            _check_split_overlap(records, splits)
    except ValueError as exc:
        leakage_status = "LEAKAGE_DETECTED"
        leakage_error = str(exc)

    report = {
        "manifest_version": manifest["manifest_version"],
        "total_requested": len(items),
        "total_built": len(manifest_rows),
        "total_failed": len(failures),
        "schema_valid_count": sum(1 for r in manifest_rows if not r["schema_errors"]),
        "main_eligible_count": sum(
            1 for r in manifest_rows if r["corpus_status"] == "main_eligible"
        ),
        "training_ready_count": sum(1 for r in manifest_rows if r["training_ready"]),
        "partial_count": sum(1 for r in manifest_rows if r["processing_status"] == "partial"),
        "split_breakdown": {
            sp: sum(1 for r in manifest_rows if r["split"] == sp)
            for sp in ("train", "validation", "test")
        },
        "leakage_status": leakage_status,
        "leakage_error": leakage_error,
        "snapshot_sha256": snapshot_info["sha256"],
        "records": manifest_rows,
        "failures": failures,
    }
    if v2:
        from src.data.corpus_v2 import summarize

        report.update(
            summarize(manifest, records, splits, manifest_rows, failures, fetched, reused)
        )
        if leakage_error:
            report["leakage_status"] = "LEAKAGE_DETECTED"
        report.update(
            total_processed=processed_count,
            schema_passes_before_content_filter=schema_passes,
            schema_validation_rate=schema_passes / len(items) if items else 0,
            preparation_pass_rate=len(manifest_rows) / len(items) if items else 0,
        )
    write_json(
        root / ("corpus_v2_build_report.json" if v2 else "corpus_24_build_report.json"), report
    )
    return report


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m scripts.annotation.build_corpus_24",
        description="Download, validate, and prepare annotation packets for the 24-report corpus.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--root", "--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument(
        "--write-aggregate-report",
        type=Path,
        default=None,
        help="Optional path inside repo (e.g. reports/corpus_24_readiness.json) for safe aggregate stats.",
    )
    args = parser.parse_args(argv)

    report = build_corpus_24(
        manifest_path=args.manifest,
        sources_path=args.sources,
        root=args.root,
        skip_download=args.skip_download,
        limit=args.limit,
        interval=args.interval,
    )
    if args.write_aggregate_report is not None:
        write_json(args.write_aggregate_report, report)

    summary = {
        "total_built": report["total_built"],
        "total_failed": report["total_failed"],
        "schema_valid_count": report["schema_valid_count"],
        "main_eligible_count": report["main_eligible_count"],
        "training_ready_count": report["training_ready_count"],
        "partial_count": report["partial_count"],
        "leakage_status": report["leakage_status"],
        "split_breakdown": report["split_breakdown"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if report["total_failed"] > 0 or report["leakage_status"] != "clean":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
