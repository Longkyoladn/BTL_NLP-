"""Run from the repository root with python -m streamlit run streamlit_app.py."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date

import streamlit as st

from src.web.report import (
    COMPANIES,
    LABELS,
    body_html,
    checks_html,
    esc,
    exports,
    info,
    metric_html,
    reject_message,
    sections,
)
from src.web.service import (
    INPUTS,
    MATRIX,
    ROOT,
    ReportError,
    available_models,
    document_context,
    extract_preview,
    read_document,
    run_model,
    sample_bytes,
    samples,
)

st.set_page_config(
    page_title="FinBrief · Tóm tắt báo cáo tài chính",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
STYLE = (ROOT / "src/web/report.css").read_text(encoding="utf8")
st.html(ROOT / "src/web/app.css")
st.html(f"<style>{STYLE}</style>")
MODELS = {
    "M3": "M3 · BiLSTM + BARTpho",
    "M4": "M4 · M3 và thử lại",
    "M1": "M1 · Lead-K + BARTpho",
    "M2": "M2 · TextRank + BARTpho",
    "quick": "Trích câu nhanh",
}
SAVED = "M3 · Kết quả đã lưu"


@st.cache_data(show_spinner=False)
def load_samples():
    return samples()


@st.cache_data(show_spinner=False)
def load_sample_tables(key):
    if not INPUTS.is_file():
        return []
    try:
        doc = read_document(sample_bytes(key))
        return document_context(doc)["primary_tables"]
    except Exception:
        return []


@st.dialog("So sánh mô hình", width="large")
def comparison():
    st.caption(
        "Kết quả trên toàn bộ 30 báo cáo Gold Test. Thời gian tính trung bình cho một báo cáo."
    )
    data = json.loads((MATRIX / "ablation_metrics_full.json").read_text(encoding="utf8"))
    labels = ["Cắt đầu", "Lead-K", "TextRank", "BiLSTM", "M3 + thử lại", "Oracle"]
    table = []
    for i, name in enumerate(labels):
        row = data[f"M{i}"]
        entry = {"Mô hình": f"M{i} · {name}"}
        for metric, field in [
            ("ROUGE-L", "rougeL"),
            ("BERTScore", "bertscore_f1"),
            ("Khớp số liệu", "number_precision"),
            ("Đạt kiểm chứng", "verified_rate"),
        ]:
            entry[metric] = f"{row[field]:.2%}".replace(".", ",")
        entry["Giây"] = round(row["avg_latency_sec"], 2)
        table.append(entry)
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(
        "**M3 và M4 cùng đạt 28/30 báo cáo.** Hai báo cáo DHC 2022 và 2023 "
        "dừng ở 248 từ, thấp hơn ngưỡng 250 từ."
    )
    st.caption(
        "Khớp số liệu tính trên các mệnh đề đã kiểm tra. Đạt kiểm chứng tính trên "
        "tất cả báo cáo. M5 dùng bằng chứng chuẩn để nghiên cứu."
    )


def infer(doc, choice, bundle):
    if choice == "quick":
        return extract_preview(doc)
    return run_model(doc, choice, bundle)


def source_panel(records):
    st.html('<div class="panel-title">Chọn báo cáo</div>')
    action = st.segmented_control(
        "Nguồn",
        ["Báo cáo mẫu", "Tải tệp lên"],
        required=True,
        default="Báo cáo mẫu" if records else "Tải tệp lên",
        label_visibility="collapsed",
        width="stretch",
    )
    pdf = False
    company, year, scope = "", 0, "consolidated"
    default = None
    if action == "Báo cáo mẫu":
        if not records:
            st.info("Chưa có bộ báo cáo mẫu. Hãy chọn Tải tệp lên.")
            return None
        companies = sorted({k.split("_")[0] for k in records})
        company = st.selectbox(
            "Doanh nghiệp", companies, format_func=lambda c: f"{c} · {COMPANIES.get(c, c)}"
        )
        keys = {k.split("_")[1]: k for k in records if k.startswith(company + "_")}
        year = st.segmented_control(
            "Năm tài chính",
            list(keys),
            default=next(iter(keys)),
            required=True,
            key=f"year-{company}",
            width="stretch",
        )
        key = keys[year]
        default = dict(records[key], source="Kết quả đã lưu", model="M3")
        choices = available_models(reuse=True) if INPUTS.is_file() else []
        choice = st.selectbox(
            "Cách xử lý",
            ["saved", *choices],
            format_func=lambda m: SAVED if m == "saved" else MODELS[m],
        )
        if choice == "saved":
            st.caption(
                "Đang xem kết quả đã chạy trên 30 báo cáo mẫu. Đổi doanh nghiệp hoặc năm để xem ngay."
            )
        else:
            st.caption(
                "Chạy BARTpho trên máy với bằng chứng BiLSTM đã lưu."
                if choice in ("M3", "M4")
                else "Trích xuất và sinh lại từ tài liệu mẫu bằng BARTpho."
            )
        tag = (key, choice)
    else:
        f = st.file_uploader(
            "Chọn báo cáo năm",
            type=["pdf", "json"],
            max_upload_size=30,
            help="PDF có lớp chữ hoặc tệp JSON DocumentRecordV1 của TV1.",
        )
        st.caption("PDF có thể chọn chữ, tối đa 150 trang. JSON theo mẫu DocumentRecordV1.")
        if not f:
            st.session_state.pop("result", None)
            st.session_state.pop("current", None)
            st.session_state.pop("upload_ctx", None)
            return None
        pdf = f.name.lower().endswith(".pdf")
        if pdf:
            company = (
                st.text_input("Mã doanh nghiệp", max_chars=16, placeholder="Ví dụ CRE")
                .strip()
                .upper()
            )
            year = st.number_input("Năm tài chính", 2000, 2099, date.today().year - 1)
            scope = st.selectbox(
                "Phạm vi",
                ["consolidated", "separate"],
                format_func=lambda s: "Hợp nhất" if s == "consolidated" else "Riêng lẻ",
            )
        choices = available_models()
        choice = st.selectbox("Cách xử lý", ["quick", *choices], format_func=MODELS.get)
        if choice == "quick":
            st.caption("Giữ nguyên câu gốc và số trang. Chưa kiểm chứng số liệu tự động.")
        else:
            st.caption(
                "Cần bảng có số liệu, đơn vị và năm rõ ràng. Chạy trên CPU có thể mất vài phút."
            )
        if "M3" not in choices:
            st.caption("M3 cho tệp mới cần đủ trọng số BiLSTM và BARTpho M3.")
        digest = hashlib.sha256(f.getbuffer()).hexdigest()
        tag = (digest, company, year, scope, choice)
        ctx_key = (digest, pdf, company, year, scope)
        if not pdf and st.session_state.get("upload_ctx_key") != ctx_key:
            try:
                parsed = read_document(f.getvalue(), False, company, year, scope)
                st.session_state.upload_ctx = document_context(parsed)
                st.session_state.upload_ctx_key = ctx_key
            except ReportError:
                st.session_state.pop("upload_ctx", None)
                st.session_state.pop("upload_ctx_key", None)

    if tag != st.session_state.get("current"):
        st.session_state.current = tag
        st.session_state.pop("result", None)
    if action == "Báo cáo mẫu":
        st.session_state.pop("upload_ctx", None)
        st.session_state.pop("upload_ctx_key", None)
    if choice == "saved":
        if INPUTS.is_file():
            st.download_button(
                "Tải JSON đầu vào",
                sample_bytes(key),
                key + ".json",
                "application/json",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )
        return default
    if st.button(
        "Tạo bản tóm tắt", type="primary", icon=":material/auto_awesome:", width="stretch"
    ):
        st.session_state.pop("result", None)
        with st.spinner("Đang xử lý báo cáo…", show_time=True):
            try:
                data = sample_bytes(key) if default else f.getvalue()
                doc = read_document(data, pdf, company, year, scope)
                bundle = default["evidence_bundle"] if default else None
                if choice != "quick" and not bundle:
                    from src.models.extractor.evidence import canonical_source_facts

                    if not canonical_source_facts(doc):
                        raise ReportError(
                            "Chưa nhận diện được chỉ tiêu trong bảng. Chọn Trích câu "
                            "nhanh hoặc dùng JSON đã chuẩn hóa."
                        )
                output = infer(doc, choice, bundle)
                output["source_tables"] = document_context(doc)["primary_tables"]
                if doc.get("processing_status") == "partial":
                    output["partial"] = True
                st.session_state.result = output
            except ReportError as error:
                st.error(str(error))
            except ImportError:
                st.error("Thiếu thư viện. Kiểm tra hướng dẫn cài đặt Streamlit của nhóm.")
            except Exception as error:
                logging.warning("Report processing failed (%s)", type(error).__name__)
                st.error(
                    "Không xử lý được tài liệu. Thử trích câu nhanh hoặc dùng JSON mẫu của TV1."
                )
    return st.session_state.get("result")


def downloads(result, brief):
    company, year, _, _ = info(result)
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{company}_{year}_{result['model']}")
    with st.popover("Tải báo cáo", icon=":material/download:", type="primary"):
        page, text, audit = exports(result, brief, STYLE)
        st.caption("Tải theo chế độ đọc đang chọn. Mở HTML và nhấn Ctrl+P để lưu PDF.")
        for label, data, ext, mime in [
            ("Báo cáo in được", page, "html", "text/html"),
            ("Văn bản", text, "txt", "text/plain"),
            ("Kèm bằng chứng", audit, "json", "application/json"),
        ]:
            st.download_button(
                f"{label} (.{ext})",
                data.encode("utf-8"),
                name + "." + ext,
                mime,
                on_click="ignore",
                width="stretch",
            )


def render_source_tables(tables, expanded=False):
    if not tables:
        return
    with st.expander("Xem bảng BCTC gốc đã bóc (mã ô & Decimal)", expanded=expanded):
        st.caption(
            "Mỗi ô bảng tài chính được khôi phục lưới hàng/cột, gắn mã vị trí p{trang}-t{bảng}-r{hàng}-c{cột} "
            "và chuẩn hóa bằng số học Decimal trước khi đưa vào mô hình."
        )
        for t in tables:
            st.markdown(f"**{t['label']}** · `{t['table_id']}` · Trang {t['page']}")
            st.dataframe(t["rows"], hide_index=True, width="stretch")


def render_upload_context(ctx):
    year = ctx["period_end"][:4]
    scope = {"annual_consolidated": "Hợp nhất", "annual_separate": "Riêng lẻ"}.get(
        ctx.get("report_type"), "Báo cáo năm"
    )
    sents = f"{ctx['sentences']:,}".replace(",", ".")
    st.html(
        f'<div class="line"><div class="doc-title">{esc(ctx["company_id"])} · {esc(year)}</div>'
        f'<span class="badge">Đã nạp ngữ cảnh tài liệu</span></div>'
        f'<div class="meta">{scope} &nbsp;·&nbsp; {ctx["pages"]} trang &nbsp;·&nbsp; '
        f'{sents} câu &nbsp;·&nbsp; {ctx["tables_total"]} bảng &nbsp;·&nbsp; '
        f'{ctx["facts_count"]} chỉ tiêu cốt lõi (Decimal)</div>'
    )
    st.info(
        "Đã bóc cấu trúc văn bản và lưới bảng tài chính đầu vào. "
        "Chọn **M3 · BiLSTM + BARTpho** ở cột trái rồi nhấn **Tạo bản tóm tắt** để chạy trực tiếp."
    )
    render_source_tables(ctx.get("primary_tables"), expanded=True)


def render(result):
    if not result:
        if ctx := st.session_state.get("upload_ctx"):
            render_upload_context(ctx)
            return
        if st.session_state.get("current") and len(st.session_state.current) == 2:
            st.info(
                "Nhấn Tạo bản tóm tắt để chạy mô hình trên báo cáo đã chọn. "
                "Quá trình này có thể mất vài phút trên CPU."
            )
            return
        st.html(
            '<div class="empty"><b>Tóm tắt báo cáo của bạn</b><p>Chọn tệp PDF hoặc JSON '
            "rồi nhấn <strong>Tạo bản tóm tắt</strong> để xem kết quả tại đây.</p></div>"
        )
        return
    company, year, checks, count = info(result)
    bundle = result["evidence_bundle"]
    status = result["overall_status"]
    scope = {"annual_consolidated": "Hợp nhất", "annual_separate": "Riêng lẻ"}.get(
        bundle.get("report_type"), "Báo cáo năm"
    )
    label = LABELS[status]
    timing = f"{result['latency_sec']:.1f}".replace(".", ",")
    if checks:
        label += f" · {count}/{len(checks)}"
    st.html(
        f'<div class="line"><div class="doc-title">{esc(company)} · {esc(year)}</div>'
        f'<span class="badge {status}">{esc(label)}</span></div>'
        f'<div class="meta">{scope} &nbsp;·&nbsp; {esc(result["model"])} &nbsp;·&nbsp; '
        f"{esc(result['source'])} &nbsp;·&nbsp; {timing} giây</div>"
    )
    if result.get("partial"):
        st.warning("Một số trang khó đọc. Kết quả chỉ bao gồm phần văn bản nhận diện được.")
    if status == "REJECTED":
        st.warning(reject_message(result))
    if status == "PREVIEW":
        st.caption("Các câu trích có số trang để bạn tự đối chiếu. Chỉ hiện mục có câu phù hợp.")
    if kpis := metric_html(result):
        st.html(kpis)
    summary, audit, evidence = st.tabs(["Tóm tắt", "Đối chiếu số liệu", "Bằng chứng"])
    with summary:
        if sections(result):
            left, right = st.columns([3, 2], vertical_alignment="center")
            with left:
                brief = (
                    st.segmented_control(
                        "Độ dài",
                        ["Đầy đủ", "Rút gọn"],
                        default="Đầy đủ",
                        required=True,
                        label_visibility="collapsed",
                        key="length",
                    )
                    == "Rút gọn"
                )
            with right, st.container(horizontal=True, horizontal_alignment="right"):
                if status != "REJECTED":
                    downloads(result, brief)
            if brief:
                st.caption("Trích câu đầu mỗi mục. Trạng thái kiểm chứng áp dụng cho bản đầy đủ.")
            st.html(body_html(sections(result, brief)))
        else:
            st.info("Không có bản tóm tắt đạt yêu cầu. Bạn có thể xem các bằng chứng đã trích.")
    with audit:
        if checks:
            st.caption(
                f"{count}/{len(checks)} mệnh đề số liệu khớp với bằng chứng của bản đầy đủ. "
                "Kết quả này không đánh giá mọi nhận định định tính."
            )
            query = st.text_input(
                "Tìm số liệu",
                placeholder="Nhập chỉ tiêu hoặc số liệu cần tìm…",
                label_visibility="collapsed",
                key="query-" + company + year,
            )
            st.html(checks_html(result, query.strip()))
        else:
            st.info("Bản này chưa có kết quả kiểm chứng số liệu.")
    with evidence:
        st.caption("Câu và vị trí trong tài liệu đầu vào. Số trang OCR có thể khác trang in.")
        src_tables = result.get("source_tables") or (
            load_sample_tables(result["sample_key"]) if result.get("sample_key") else []
        )
        render_source_tables(src_tables, expanded=False)
        if bundle.get("facts"):
            from src.web.report import fact_text

            with st.expander("Xem bảng số liệu trích xuất (Decimal & mã ô nguồn)"):
                st.dataframe(
                    [
                        {
                            "Chỉ tiêu": f["metric"],
                            "Giá trị · năm · trang": fact_text(f),
                            "Ô nguồn": " · ".join(f.get("evidence_ids", [])),
                        }
                        for f in bundle["facts"]
                    ],
                    hide_index=True,
                    width="stretch",
                )
        for s in bundle.get("sentences", []):
            st.html(
                f'<div class="check"><b>Trang {esc(s["page"])}</b> · '
                f"{esc(s['sentence_id'])}<div>{esc(s['text'])}</div></div>"
            )
        if not bundle.get("sentences"):
            st.info("Không có câu trích xuất.")


with st.container(key="top"):
    brand, tools = st.columns([3, 2], vertical_alignment="center")
    with brand:
        st.html('<div class="brand"><span class="logo"><i></i><i></i><i></i></span>FinBrief</div>')
    with tools, st.container(horizontal=True, horizontal_alignment="right"):
        if (MATRIX / "ablation_metrics_full.json").is_file() and st.button(
            "So sánh mô hình", icon=":material/bar_chart:", type="tertiary"
        ):
            comparison()
st.html(
    '<div class="hero"><h1>Tóm tắt báo cáo tài chính</h1>'
    "<p>Đọc nhanh kết quả kinh doanh, dòng tiền và rủi ro. Đối chiếu từng số liệu với báo cáo gốc.</p></div>"
)
sidebar, content = st.columns([1, 2.28], gap="medium")
with sidebar:
    with st.container(key="source", border=True):
        selected = source_panel(load_samples())
    with st.expander("Hướng dẫn sử dụng", icon=":material/help_outline:"):
        st.markdown(
            "**Báo cáo mẫu** cho phép xem ngay kết quả M3 hoặc chạy lại nếu đã có trọng số.\n\n"
            "**Tải tệp lên** để phân tích một báo cáo năm. Chọn trích câu để đọc nhanh "
            "hoặc BARTpho để sinh bản bốn mục.\n\n"
            "**Tải báo cáo** lưu bản đầy đủ hoặc rút gọn. Tệp tải lên chỉ được xử lý trên máy chạy ứng dụng."
        )
with content, st.container(key="report", border=True):
    render(selected)
