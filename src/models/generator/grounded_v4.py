"""M3 V4: realize decoder-selected financial topics from visible slots only."""

import re
from decimal import Decimal

from .slots import MARKERS

# Keep the model's choice of topics, never copy free-form amounts or causes.
TOPICS = {
    "revenue": "doanh thu thuần",
    "gross_profit": "lợi nhuận gộp",
    "net_profit": "lợi nhuận sau thuế",
    "gross_margin": "biên lợi nhuận gộp",
    "net_margin": "biên lợi nhuận ròng",
    "total_assets": "tổng tài sản",
    "total_liabilities": "tổng nợ phải trả",
    "equity": "vốn chủ sở hữu",
    "cfo": "dòng tiền kinh doanh",
    "total_debt": "tổng nợ vay",
    "inventory": "hàng tồn kho",
    "receivables": "phải thu",
    "interest_expense": "chi phí lãi vay",
}
PATTERN = re.compile(r"(-?\d{1,3}(?:\.\d{3})*,\d{2})( tỷ đồng|%)")


def realize(text: str, values: dict[str, str]) -> str:
    """Hybrid decoder. Missing topics and invalid lengths remain visible to validation."""
    if not all(m in text for m in MARKERS):
        raise ValueError("Missing summary section")
    if not re.fullmatch(r"20\d\d", values.get("<year_now>", "")) or str(
        int(values["<year_now>"]) - 1
    ) != values.get("<year_prev>"):
        raise ValueError("Invalid fiscal years")
    raw = text.lower()
    if not any(word in raw for word in ("doanh thu", "lợi nhuận", "tổng tài sản")):
        raise ValueError("No financial topics in model output")

    def slot(key: str, when: str = "now") -> str:
        tag = f"<{key}_{when}>"
        match = PATTERN.fullmatch(values.get(tag, ""))
        expected = "%" if key.endswith(("_margin", "_yoy")) else " tỷ đồng"
        return tag if match and match[2] == expected else ""

    def number(t: str) -> Decimal:
        return Decimal(values[t].split()[0].rstrip("%").replace(".", "").replace(",", "."))

    def direction(a: str, b: str) -> str:
        return "tăng" if number(a) > number(b) else "giảm" if number(a) < number(b) else ""

    business: list[str] = []
    finance: list[str] = []
    drivers: list[str] = []
    risks: list[str] = []
    for key, name in TOPICS.items():
        if name not in raw:
            continue
        now, prev = slot(key), slot(key, "prev")
        label = name.capitalize()
        if not now:
            continue
        if key in ("revenue", "gross_profit", "net_profit"):
            start = "Trong năm <year_now>, doanh thu thuần" if key == "revenue" else label
            # Reuse a safe decoder phrase only for its own metric and period.
            verb = (
                "ở mức"
                if re.search(re.escape(name) + r" ở mức\s*" + re.escape(now), raw)
                else "đạt"
            )
            business.append(f"{start} {verb} {now}.")
            if prev:
                business.append(f"Năm <year_prev>, {name} ở mức {prev}.")
                yoy = slot(key + "_yoy")
                if yoy and number(prev) > 0 and (number(now) - number(prev)) * number(yoy) >= 0:
                    business.append(f"Tỷ lệ tăng trưởng {name} là {yoy} so với năm trước.")
        elif key.endswith("_margin"):
            business.append(f"{label} trong kỳ là {now}.")
            if prev:
                business.append(f"Năm <year_prev>, {name} là {prev}.")
                trend = direction(now, prev)
                if trend:
                    drivers.append(f"{label} {trend} so với năm trước.")
        elif key in ("total_assets", "total_liabilities", "equity", "total_debt"):
            finance.append(f"{label} cuối kỳ ở mức {now}.")
            if prev:
                finance.append(f"Số dư cuối năm <year_prev> của {name} là {prev}.")
        elif key == "cfo":
            finance.append(f"Dòng tiền kinh doanh trong năm ở mức {now}.")
            if prev:
                finance.append(f"Năm <year_prev>, dòng tiền kinh doanh là {prev}.")
            if number(now) < 0:
                risks.append(
                    "Dòng tiền kinh doanh âm, cần theo dõi khả năng tạo tiền từ hoạt động chính."
                )
        elif key == "inventory":
            risks.append(f"Hàng tồn kho cuối kỳ là {now}.")
            if prev:
                risks.append(f"Cuối năm <year_prev>, hàng tồn kho là {prev}.")
                if direction(now, prev):
                    risks.append(f"Hàng tồn kho {direction(now, prev)} so với cuối năm trước.")
        elif key == "interest_expense":
            finance.append(f"Chi phí lãi vay trong năm là {now}.")
            if prev:
                finance.append(f"Năm <year_prev>, chi phí lãi vay là {prev}.")
        # TV2 receivables has ambiguous scope. Do not label it as the total.
    if "dòng tiền kinh doanh" in raw and slot("cfo") and slot("net_profit"):
        cash, profit = number(slot("cfo")), number(slot("net_profit"))
        if cash < profit and profit > 0:
            risks.append(
                "Dòng tiền kinh doanh thấp hơn lợi nhuận sau thuế, cần theo dõi khả năng chuyển lợi nhuận thành tiền."
            )
        elif cash > 0 and profit < 0:
            drivers.append(
                "Hoạt động kinh doanh tạo ra dòng tiền dương trong khi doanh nghiệp ghi nhận lỗ sau thuế."
            )
    if "nợ phải trả" in raw and slot("total_liabilities") and slot("equity"):
        if number(slot("total_liabilities")) > number(slot("equity")) > 0:
            risks.append(
                "Nợ phải trả cao hơn vốn chủ sở hữu, cần theo dõi khả năng thanh toán khi các nghĩa vụ đến hạn."
            )
    if "phải thu" in raw and slot("receivables"):
        risks.append(
            "Cần đối chiếu các khoản phải thu ngắn hạn và dài hạn trước khi kết luận về tổng phải thu."
        )
    if "tổng nợ vay" in raw and not slot("total_debt"):
        short, long = slot("short_term_debt"), slot("long_term_debt")
        if (
            short
            and long
            and number(short) >= 0
            and number(long) >= 0
            and number(short) > number(long)
        ):
            risks.append(
                "Nợ vay ngắn hạn cao hơn nợ vay dài hạn, cần theo dõi lịch thanh toán các khoản vay đến hạn."
            )
    if (
        not risks
        and slot("revenue")
        and slot("revenue", "prev")
        and number(slot("revenue")) < number(slot("revenue", "prev"))
    ):
        risks.append(
            "Doanh thu thuần giảm so với năm trước, cần theo dõi diễn biến doanh thu trong kỳ tiếp theo."
        )
    drivers.append(
        "Chưa đủ bằng chứng trong phần trích xuất để xác định nguyên nhân cụ thể của các biến động."
    )
    return "\n".join(
        f"{marker} {' '.join(lines)}"
        for marker, lines in zip(MARKERS, (business, finance, drivers, risks), strict=True)
    )
