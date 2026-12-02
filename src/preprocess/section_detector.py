"""Title rules preserve document structure; they do not select salient content."""

SECTIONS = {
    "balance_sheet": ("bảng cân đối kế toán", "báo cáo tình hình tài chính"),
    "income_statement": ("kết quả hoạt động kinh doanh",),
    "cash_flow_statement": ("lưu chuyển tiền tệ",),
    "profit_change_explanation": ("giải trình biến động", "giải trình lợi nhuận"),
    "material_notes": ("thuyết minh báo cáo tài chính",),
}


def detect_section(text: str) -> str:
    for section, titles in SECTIONS.items():
        if any(title in text.lower() for title in titles):
            return section
    return "unknown"
