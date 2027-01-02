"""Local sources and inference. Stored runs never substitute for a new upload."""

from __future__ import annotations

import hashlib
import json
import os
import re
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from schemas.contracts import DocumentRecordV1Contract
from src.models.extractor.baselines import score_baseline
from src.models.extractor.records import validate_document
from src.pipeline.runner import PipelineConfig, run_pipeline

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "artifacts/gold30-results-extracted/artifacts/gold-test-30-matrix"
INPUTS = ROOT / "data/incoming/tv1-v2-fe90287adcf47561-test-inputs.zip"
LIMIT = 30 * 1024 * 1024
METHODS = {"M1": "lead-k", "M2": "textrank", "M3": "bilstm", "M4": "bilstm"}
SECTIONS = {
    "business_results": "Kết quả kinh doanh",
    "financial_position_and_cash_flow": "Tài chính và dòng tiền",
    "main_drivers": "Nguyên nhân biến động",
    "risks_and_watch_items": "Rủi ro và điểm cần lưu ý",
}


class ReportError(ValueError):
    """Message safe to show without exposing local paths or uploaded content."""


def samples():
    path = MATRIX / "M3/predictions.json"
    if not path.is_file():
        return {}
    return {r["sample_key"]: r for r in json.loads(path.read_text(encoding="utf8"))}


def sample_bytes(key):
    with ZipFile(INPUTS) as archive:
        return archive.read(f"processed/test/{key}.json")


_SECTION_ORDER = ("income_statement", "balance_sheet", "cash_flow_statement")
_SECTION_LABELS = {
    "income_statement": "Kết quả kinh doanh (KQKD)",
    "balance_sheet": "Bảng cân đối kế toán (CĐKT)",
    "cash_flow_statement": "Lưu chuyển tiền tệ (LCTT)",
}


def primary_tables(doc, max_rows=14):
    """Extract readable primary BCTC tables with raw values, cell IDs and Decimal values."""
    year = str(doc.get("period_end") or "")[:4]
    prev = str(int(year) - 1) if year.isdigit() else ""
    cur_p = f"{year}-FY" if year else ""
    prev_p = f"{prev}-FY" if prev else ""
    grouped = {k: [] for k in _SECTION_ORDER}
    for table in doc.get("tables") or []:
        sec = table.get("section_type")
        if sec not in grouped:
            continue
        by_row: dict[int, dict[str, dict]] = {}
        for cell in table.get("cells") or []:
            period = cell.get("period")
            if period in (cur_p, prev_p) and cell.get("normalized_value") is not None:
                by_row.setdefault(cell["row_index"], {})[period] = cell
        rows = []
        for r_idx in sorted(by_row):
            pair = by_row[r_idx]
            cur = pair.get(cur_p)
            prv = pair.get(prev_p)
            anchor = cur or prv
            if not anchor:
                continue
            label = " ".join(str(anchor.get("row_label") or "").split())
            if not label:
                continue
            unit = anchor.get("normalized_unit") or anchor.get("raw_unit") or ""
            dec = f"{cur['normalized_value']} {unit}".strip() if cur else "—"
            rows.append(
                {
                    "Mã ô nguồn": anchor["cell_id"],
                    "Chỉ tiêu": label,
                    f"Năm {year} (gốc)": cur["raw_text"] if cur else "—",
                    f"Năm {prev} (gốc)": prv["raw_text"] if prv else "—",
                    "Chuẩn hóa Decimal": dec,
                }
            )
            if len(rows) >= max_rows:
                break
        if rows:
            grouped[sec].append(
                {
                    "table_id": table["table_id"],
                    "page": table["page"],
                    "section": sec,
                    "label": _SECTION_LABELS[sec],
                    "rows": rows,
                }
            )
    selected = []
    for sec in _SECTION_ORDER:
        if grouped[sec]:
            selected.append(grouped[sec][0])
    return selected


def document_context(doc):
    """Summarize parsed structure (pages, sentences, tables, canonical Decimal facts)."""
    from src.models.extractor.evidence import canonical_source_facts

    try:
        facts = canonical_source_facts(doc) if doc.get("tables") else []
    except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
        facts = []
    return {
        "company_id": doc.get("company_id") or "Báo cáo",
        "period_end": str(doc.get("period_end") or ""),
        "report_type": doc.get("report_type"),
        "pages": len(doc.get("pages") or []),
        "sentences": len(doc.get("sentences") or []),
        "tables_total": len(doc.get("tables") or []),
        "facts_count": len(facts),
        "primary_tables": primary_tables(doc),
    }


def read_document(data: bytes, pdf=False, company="", year=0, scope="consolidated"):
    if not data or len(data) > LIMIT:
        raise ReportError("Chọn một tệp có dữ liệu, tối đa 30 MB.")
    if pdf:
        from src.preprocess.pdf_reader import read_pdf
        from src.preprocess.processor import process_pages

        if not data.startswith(b"%PDF-"):
            raise ReportError("Tệp này không có định dạng PDF hợp lệ.")
        if not re.fullmatch(r"[A-Z0-9.-]{2,16}", company) or not 2000 <= year <= 2099:
            raise ReportError("Nhập mã doanh nghiệp và năm tài chính của báo cáo.")
        checksum = hashlib.sha256(data).hexdigest()
        row = dict(
            document_id="sha256:" + checksum,
            company_id=company,
            format="pdf",
            period_end=f"{year}-12-31",
            report_type="annual_" + scope,
            report_scope=scope,
            sha256=checksum,
            relative_path="upload.pdf",
            number_locale="vi",
        )
        config = {"corpus_v2": True, "ocr_enabled": False, "max_pages": 150}
        try:
            pages = read_pdf(BytesIO(data), config)
            for page in pages:
                for table in page["tables"]:
                    # pdfplumber already expands merged cells. Leave covered cells empty.
                    rows = [[cell or "" for cell in line] for line in table["rows"]]
                    table.update(
                        rows=rows,
                        physical_rows=rows,
                        invalid_spans=False,
                        physical_spans=[[(1, 1)] * len(line) for line in rows],
                    )
            doc = process_pages(pages, row, ROOT, config)
        except Exception as error:
            if "PDF_PAGE_LIMIT" in str(error):
                raise ReportError("PDF vượt quá giới hạn 150 trang.") from error
            raise ReportError(
                "Không đọc được văn bản. Hãy dùng PDF có thể chọn chữ, "
                "không đặt mật khẩu, hoặc JSON đã qua OCR."
            ) from error
    else:
        try:
            doc = json.loads(data.decode("utf-8-sig"))
        except (UnicodeError, ValueError, RecursionError) as error:
            raise ReportError("Tệp JSON không hợp lệ. Hãy kiểm tra mã hóa UTF-8.") from error
    try:
        DocumentRecordV1Contract.model_validate(doc)
        validate_document(doc)
        if not re.fullmatch(r"20[0-9]{2}(-[0-9]{2}-[0-9]{2})?", doc.get("period_end") or ""):
            raise ReportError("Thiếu năm tài chính hợp lệ trong trường period_end.")
        if not doc["sentences"] or not any(s["text"].strip() for s in doc["sentences"]):
            raise ReportError("Tài liệu chưa có câu nào để tóm tắt.")
        if len(doc["sentences"]) > 15000 or len(doc["pages"]) > 300:
            raise ReportError("Tài liệu quá dài. Chọn một báo cáo riêng lẻ.")
    except ReportError:
        raise
    except (ValueError, TypeError, KeyError) as error:
        raise ReportError(
            "Cần JSON DocumentRecordV1 của TV1 có pages, sentences và mã "
            "tài liệu nhất quán. Có thể tải tệp mẫu ở mục Báo cáo mẫu."
        ) from error
    return doc


def weights(model):
    base = Path(os.getenv("TV3_CHECKPOINT_DIR", ROOT / "checkpoints/tv3"))
    return base / ("M3" if model == "M4" else model) / "best_model"


def extractor():
    return Path(os.getenv("TV2_CHECKPOINT", ROOT / "checkpoints/tv2/bilstm_best.ckpt"))


def available_models(reuse=False):
    return [
        m
        for m in ("M3", "M4", "M1", "M2")
        if (reuse or METHODS[m] != "bilstm" or extractor().is_file())
        and all(
            (weights(m) / f).is_file()
            for f in (
                "tv3_generation_config.json",
                "config.json",
                "model.safetensors",
                "dict.txt",
                "sentencepiece.bpe.model",
            )
        )
    ]


def run_model(doc, model, saved_bundle=None):
    from src.models.generator import BartphoGenerator, GenerationError, GeneratorConfig

    start = perf_counter()
    reuse = METHODS[model] == "bilstm" and saved_bundle is not None
    if model not in available_models(reuse):
        raise ReportError("Chưa có đủ trọng số để chạy cấu hình này.")
    if model == "M2" and len(doc["sentences"]) > 3500:
        raise ReportError("Báo cáo có quá nhiều câu để chạy TextRank đầy đủ. Hãy chọn M1.")
    local = weights(model).resolve()
    config = GeneratorConfig.from_json(local / "tv3_generation_config.json").model_copy(
        update=dict(
            model_name_or_path=str(local),
            local_files_only=True,
            device="auto",
            hybrid_v4=True,
            use_fact_slots=True,
            use_year_slots=True,
        )
    )
    cfg = PipelineConfig(
        extractor_method=METHODS[model],
        extractor_tokenizer=str(local),
        extractor_checkpoint=str(extractor()) if METHODS[model] == "bilstm" and not reuse else None,
        top_k=15,
        token_budget=1024,
        section_bonus=0.10 if METHODS[model] == "bilstm" else 0,
        fact_policy="canonical_fact_sheet",
        max_retries=int(model == "M4"),
        generator_backend="bartpho",
        reference_period=doc["period_end"][:4] + "-FY",
    )
    try:
        result = run_pipeline(
            doc,
            cfg,
            generator=BartphoGenerator(config),
            evidence_bundle=saved_bundle if reuse else None,
        ).to_dict()
    except GenerationError as error:
        details = error.details
        if "raw_text" not in details and details.get("status") != "INVALID_FORMAT":
            raise ReportError(
                "BARTpho không sinh được bản tóm tắt. Kiểm tra trọng số, "
                "bộ nhớ và các bảng số liệu đầu vào."
            ) from error
        result = dict(
            overall_status="REJECTED",
            verified_summary=None,
            evidence_bundle=details.get("evidence_bundle", {}),
            generation_error={"error": details.get("format_error", str(error))},
            retries_used=details.get("retries_used", 0),
        )
    return dict(
        result,
        latency_sec=perf_counter() - start,
        model=model,
        source="BARTpho chạy trực tiếp" + (" · Bằng chứng BiLSTM đã lưu" if reuse else ""),
    )


def extract_preview(doc):
    """Verbatim sentences for documents without reliable tables or a local checkpoint."""
    from src.models.extractor.evidence import canonical_source_facts

    start = perf_counter()
    groups = [
        r"doanh thu|lợi nhuận|giá vốn|kinh doanh|lãi gộp",
        r"tài sản|nguồn vốn|dòng tiền|lưu chuyển tiền|nợ phải trả|vốn chủ",
        r"nguyên nhân|chủ yếu do|giải trình|ảnh hưởng|biến động|xuất phát từ",
        r"rủi ro|dự phòng|quá hạn|khó đòi|tồn kho|khả năng thanh toán",
    ]
    buckets = [[] for _ in groups]
    seen = set()
    for sentence in sorted(doc["sentences"], key=lambda s: s["source_order"]):
        line = " ".join(sentence["text"].split())
        if line.casefold() in seen or not 6 <= len(line.split()) <= 85:
            continue
        seen.add(line.casefold())
        for index in (3, 2, 1, 0):
            if re.search(groups[index], line, re.I):
                buckets[index].append(sentence)
                break
    if not any(buckets):
        raise ReportError("Không tìm thấy câu tiếng Việt về tài chính. Hãy kiểm tra lại nội dung.")
    sections, evidence = {}, []
    methods = set()
    for key, candidates in zip(SECTIONS, buckets):
        if not candidates:
            continue
        # Bound the similarity graph and sample across the whole report.
        pool = candidates[:: (len(candidates) + 399) // 400]
        method, scores = score_baseline("textrank", pool, neighbors=8)
        methods.add(method)

        def priority(s):
            text = s["text"].casefold()
            year = doc["period_end"][:4]
            years = re.findall(r"\b20\d{2}\b", text)
            amount = re.search(r"\d[\d.,]*\s*(?:%|tỷ|triệu|đồng|vnd)", text)
            return (bool(amount), not years or year in years, scores.get(s["sentence_id"], 0))

        best = sorted(pool, key=priority, reverse=True)[:3]
        best.sort(key=lambda s: s["source_order"])
        sections[key] = "\n".join(" ".join(s["text"].split()) + f" (tr. {s['page']})" for s in best)
        evidence.extend(best)
    try:
        facts = canonical_source_facts(doc) if doc.get("tables") else []
    except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
        # A partially parsed table must not prevent reading the original sentences.
        facts = []
    return dict(
        overall_status="PREVIEW",
        model="Trích câu",
        preview=sections,
        source=" / ".join(
            n for k, n in [("textrank", "TextRank"), ("lead-k", "Lead-K")] if k in methods
        ),
        latency_sec=perf_counter() - start,
        evidence_bundle=dict(
            company_id=doc.get("company_id"),
            period_end=doc["period_end"],
            report_type=doc.get("report_type"),
            facts=facts,
            sentences=evidence,
        ),
    )
