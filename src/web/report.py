"""Shared rendering for the screen and self-contained printable downloads."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from html import escape

from src.models.generator.slots import display

from .service import SECTIONS

LABELS = {
    "VERIFIED": "Đạt kiểm chứng",
    "REJECTED": "Chưa đạt",
    "PREVIEW": "Chưa kiểm chứng",
}
COMPANIES = {
    "CRE": "Bất động sản Thế Kỷ",
    "CTR": "Công trình Viettel",
    "DGW": "Thế Giới Số",
    "DHC": "Đông Hải Bến Tre",
    "GEG": "Điện Gia Lai",
    "GMD": "Gemadept",
    "HHV": "Hạ tầng giao thông Đèo Cả",
    "PAN": "Tập đoàn PAN",
    "REE": "Cơ Điện Lạnh",
    "VCG": "Vinaconex",
}


def esc(value):
    return escape(str(value))


def info(result):
    b = result["evidence_bundle"]
    company = b.get("company_id") or "Báo cáo"
    year = str(b.get("period_end") or "")[:4]
    verified = result.get("verified_summary") or {}
    checks = verified.get("claim_results", [])
    count = sum(c["status"] == "verified" for c in checks)
    return company, year, checks, count


def sections(result, brief=False):
    full = (result.get("verified_summary") or {}).get("summary") or result.get("preview", {})
    output = {}
    for key, label in SECTIONS.items():
        if text := full.get(key):
            if brief:
                # Only whole sentences, never split thousands separators or page references.
                text = (
                    text.splitlines()[0]
                    if result.get("preview")
                    else re.split(r"(?<=[.!?])\s+", text, maxsplit=2)[0]
                )
            output[label] = text
    return output


def reject_message(result):
    reason = str(result.get("generation_error") or "")
    match = re.search(r"between 250 and 400 words, got (\d+)", reason)
    if match:
        return (
            f"Bản sinh có {match[1]} từ, ngoài giới hạn 250–400 từ. "
            "Hệ thống dừng trước bước kiểm chứng số liệu."
        )
    if not result.get("verified_summary"):
        return "Chưa tạo được bản tóm tắt đủ bốn mục theo yêu cầu. Hãy thử chế độ trích câu."
    return "Một số số liệu chưa khớp bằng chứng. Hãy xem chi tiết trước khi sử dụng."


def metrics(result):
    bundle = result["evidence_bundle"]
    year = info(result)[1]
    facts = {f["metric"]: f for f in bundle.get("facts", []) if f["period"] == year + "-FY"}
    output = []
    for key, label in [
        ("revenue", "Doanh thu thuần"),
        ("net_profit", "Lợi nhuận sau thuế"),
        ("total_assets", "Tổng tài sản"),
    ]:
        if f := facts.get(key):
            value = display(f["value"], f["unit"])
            change = facts.get(key + "_yoy")
            pct = None
            if change and change["unit"] == "percent":
                pct = Decimal(str(change["value"]))
            output.append((label, value, pct))
    return output


def metric_html(result):
    cards = []
    for label, value, pct in metrics(result):
        amount = value.removesuffix(" tỷ đồng")
        trend = '<span class="delta neutral">Chưa có so sánh</span>'
        if pct is not None:
            color = "down" if pct < 0 else "up" if pct > 0 else "neutral"
            arrow = "↘" if pct < 0 else "↗" if pct > 0 else "→"
            trend = f'<span class="delta {color}">{arrow} {str(abs(pct)).replace(".", ",")}%</span>'
            trend += " so với năm trước"
        cards.append(
            f"<div><div>{label}</div><b>{esc(amount)}</b> tỷ đồng"
            f'<div class="trend">{trend}</div></div>'
        )
    return '<div class="metrics">' + "".join(cards) + "</div>" if cards else ""


def body_html(parts):
    return "".join(
        f'<section class="story"><h3><span>{n:02}</span>{esc(label)}</h3>'
        f"<p>{esc(text).replace(chr(10), '<br>')}</p></section>"
        for n, (label, text) in enumerate(parts.items(), 1)
    )


def fact_text(fact):
    raw = str(fact["value"])
    unit = fact["unit"]
    if unit == "VND" and re.fullmatch(r"-?\d+", raw):
        raw = f"{int(raw):,}".replace(",", ".")
        unit = "đồng"
    elif unit == "percent":
        raw = raw.replace(".", ",")
    unit = {
        "percent": "%",
        "million_VND": "triệu đồng",
        "billion_VND": "tỷ đồng",
        "thousand_VND": "nghìn đồng",
    }.get(unit, unit)
    return f"{raw} {unit} · {fact['period'][:4]} · tr. {fact.get('page') or '—'}"


def checks_html(result, query=""):
    facts = {f["fact_id"]: f for f in result["evidence_bundle"].get("facts", [])}
    rows = []
    for claim in info(result)[2]:
        text = claim["claim_text"]
        refs = [facts[k] for k in claim.get("matched_fact_ids", []) if k in facts]
        sources = [fact_text(f) for f in refs]
        reason = claim.get("reason") or "Chưa tìm thấy ô khớp"
        if query.casefold() not in " ".join([text] + sources).casefold():
            continue
        ok = claim["status"] == "verified"
        source = "<br>".join(esc(s) for s in sources) or esc(reason)
        ids = [i for f in refs for i in f.get("evidence_ids", [])]
        rows.append(
            f'<div class="check"><b class="{"up" if ok else "down"}">'
            f"{'✓ Khớp' if ok else 'Cần xem lại'}</b> {esc(text)}"
            f"<div>{source}</div><small>{esc(' · '.join(ids))}</small></div>"
        )
    return "".join(rows) or "<p>Không tìm thấy số liệu phù hợp.</p>"


def exports(result, brief, css):
    company, year, checks, count = info(result)
    state = LABELS[result["overall_status"]]
    mode = "Rút gọn" if brief else "Đầy đủ"
    title = f"{company} · Báo cáo tài chính năm {year}"
    line = f"{result['model']} · {result['source']} · {mode} · {state}"
    if checks:
        line += f" · Khớp {count}/{len(checks)} số liệu trên bản đầy đủ"
    parts = sections(result, brief)
    text = "\n\n".join([title, line] + [f"{k}\n{v}" for k, v in parts.items()])
    page = (
        f'<!doctype html><html lang="vi"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{esc(title)}</title><style>{css}</style><body class="print">'
        f"<main><strong>FinBrief</strong><h1>{esc(title)}</h1><p>{esc(line)}</p>"
        f"{metric_html(result)}{body_html(parts)}</main></body></html>"
    )
    audit = dict(
        company=company,
        year=year,
        model=result["model"],
        source=result["source"],
        status=result["overall_status"],
        latency_sec=result["latency_sec"],
        view=mode,
        sections=parts,
        full_report_checks=checks,
        facts=result["evidence_bundle"].get("facts", []),
        sentences=result["evidence_bundle"].get("sentences", []),
    )
    return page, text, json.dumps(audit, ensure_ascii=False, indent=2)
