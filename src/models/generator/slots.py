"""Pilot: teach the decoder to point to visible financial evidence by metric and period."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from schemas.contracts import REQUIRED_SUMMARY_SECTIONS

METRICS = """revenue gross_profit net_profit total_assets total_liabilities equity
cfo inventory total_debt receivables interest_expense gross_margin net_margin
current_assets current_liabilities cfi cff closing_cash long_term_debt short_term_debt
receivables_long receivables_short debt_to_equity current_ratio
revenue_yoy gross_profit_yoy net_profit_yoy inventory_yoy receivables_yoy
interest_expense_yoy""".split()
MARKERS = tuple(f"[{s}]" for s in REQUIRED_SUMMARY_SECTIONS)
SLOTS = tuple(f"<{m}_{y}>" for m in METRICS for y in ("now", "prev"))
# Regular added tokens survive decode(skip_special_tokens=True).
TOKENS = (*MARKERS, *SLOTS)
AMOUNT = re.compile(r"(?<![\d.,+\-])(-?\d[\d.]*,\d+)( tỷ đồng| triệu đồng|%)")
TAG = re.compile(r"<[a-zA-Z_0-9]+>")


YEARS = ("<year_now>", "<year_prev>")


def years(bundle: dict[str, Any]) -> dict[str, str]:
    year = str(bundle.get("period_end", ""))[:4]
    if not re.fullmatch(r"20\d{2}", year):
        raise ValueError("Missing report year")
    return {"<year_now>": year, "<year_prev>": str(int(year) - 1)}


def register(tokenizer: Any, use_years: bool = False) -> None:
    tokens = (*TOKENS, *YEARS) if use_years else TOKENS
    tokenizer.add_tokens(list(tokens))
    for token in tokens:
        if tokenizer.encode(token, add_special_tokens=False) != [
            tokenizer.convert_tokens_to_ids(token)
        ]:
            raise ValueError(f"Non-atomic marker {token}")


def token_for(metric: str, period: str, year: str) -> str:
    if metric not in METRICS or not re.fullmatch(r"\d{4}", year):
        return ""
    if period == year + "-FY":
        return f"<{metric}_now>"
    if period == f"{int(year) - 1}-FY":
        return f"<{metric}_prev>"
    return ""


def display(value: Any, unit: str) -> str:
    n = Decimal(str(value))
    if not n.is_finite():
        raise ValueError("Invalid fact value")
    if unit == "percent":
        suffix = "%"
    elif unit in ("VND", "million_VND", "billion_VND", "thousand_VND"):
        n *= Decimal(
            {"VND": "1e-9", "thousand_VND": "1e-6", "million_VND": "1e-3", "billion_VND": "1"}[unit]
        )
        suffix = " tỷ đồng"
    else:
        raise ValueError(f"Cannot convert {unit} to VND")
    n = n.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{n:,.2f}".translate(str.maketrans(",.", ".,")) + suffix


def mapping(bundle: dict[str, Any], kept: list[str], use_years: bool = False) -> dict[str, str]:
    """No reference summary or external fact lookup is allowed here."""
    year = str(bundle.get("period_end", ""))[:4]
    result: dict[str, str] = years(bundle) if use_years else {}
    for f in bundle["facts"]:
        if f["fact_id"] not in kept:
            continue
        tag = token_for(f["metric"], f["period"], year)
        if not tag or f["unit"] not in (
            "VND",
            "percent",
            "million_VND",
            "billion_VND",
            "thousand_VND",
        ):
            continue
        if tag in result:
            raise ValueError(f"Duplicate slot {tag}")
        result[tag] = display(f["value"], f["unit"])
    return result


def mask(text: str, values: dict[str, str]) -> str:
    # Keep ambiguous and unsupported mentions literal. Never pick a fact by proximity.
    reverse: dict[str, list[str]] = {}
    for key, val in values.items():
        reverse.setdefault(val, []).append(key)

    def sub(match: re.Match[str]) -> str:
        ids = reverse.get(match.group(), [])
        return ids[0] if len(ids) == 1 else match.group()

    text = AMOUNT.sub(sub, text)
    for tag in YEARS:
        if tag in values:
            text = re.sub(r"(?i)(?<=năm )" + values[tag] + r"\b(?![.,]\d)", tag, text)
    return text


def restore(text: str, values: dict[str, str]) -> str:
    def sub(m: re.Match[str]) -> str:
        if m.group() not in values:
            raise ValueError(f"Unavailable slot {m.group()}")
        return " " + values[m.group()]

    text = TAG.sub(sub, text)
    if "<" in text or ">" in text:
        raise ValueError("Malformed slot")
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]+", " ", text)).strip()


def unavailable(tokenizer: Any, values: dict[str, str]) -> list[int]:
    return [tokenizer.convert_tokens_to_ids(t) for t in SLOTS if t not in values]


def init_tokens(model: Any, tokenizer: Any, use_years: bool = False) -> None:
    """Seed each new embedding from Vietnamese words for its meaning and period."""
    import torch

    from .inputs import METRIC_VI

    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    weights = model.get_input_embeddings().weight
    labels = ["Kết quả kinh doanh", "Tài chính và dòng tiền", "Nguyên nhân", "Rủi ro"]
    with torch.no_grad():
        for i, key in enumerate((*TOKENS, *YEARS) if use_years else TOKENS):
            if i < len(MARKERS):
                label = labels[i]
            else:
                metric, period = key[1:-1].rsplit("_", 1)
                label = METRIC_VI.get(metric.removesuffix("_yoy"), metric)
                if metric.endswith("_yoy"):
                    label += " tăng trưởng"
                label += " năm nay" if period == "now" else " năm trước"
            ids = tokenizer.encode(label, add_special_tokens=False)
            vector = weights[ids].mean(0)
            scale = weights[ids].norm(dim=1).mean() / vector.norm().clamp_min(1e-8)
            weights[tokenizer.convert_tokens_to_ids(key)].copy_(vector * scale)


def preview(model: Any, tokenizer: Any, rows: list[dict[str, Any]], config: Any) -> dict[str, Any]:
    """Fixed validation subset for diagnostics. No references enter generate()."""
    import torch

    from scripts.annotation.validate_annotations import validate_single_annotation
    from src.evaluation.metrics import _rouge_l_f1

    from .formatting import parse_summary

    valid = verified = 0
    rouge = 0.0
    for row in rows:
        ids = torch.tensor([row["input_ids"]], device=model.device)
        tokens = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=True,
            suppress_tokens=unavailable(tokenizer, row["slots"]),
            **config.generation_kwargs(),
        )
        text = tokenizer.decode(tokens[0], skip_special_tokens=True)
        try:
            draft = parse_summary(
                restore(ground(text, row["slots"], hybrid_v4=config.hybrid_v4), row["slots"])
            )
        except ValueError:
            continue
        valid += 1
        pred = " ".join(draft[key] for key in REQUIRED_SUMMARY_SECTIONS)
        ref = " ".join(row["reference"][key] for key in REQUIRED_SUMMARY_SECTIONS)
        rouge += _rouge_l_f1(pred.lower().split(), ref.lower().split())
        verdict = validate_single_annotation(
            {"facts": row["facts"], "period": row["period"], "gold_summary": draft}
        )
        verified += int(verdict["verifier_status"] == "VERIFIED")
    return {
        "samples": len(rows),
        "format_compliance_rate": valid / len(rows),
        "verified_draft_rate": verified / len(rows),
        "rougeL": rouge / len(rows),
    }


def ground(text: str, values: dict[str, str], *, hybrid_v4: bool = False) -> str:
    """Correct single-period clauses and check common qualitative claims against visible slots."""
    if hybrid_v4:
        from .grounded_v4 import realize

        return realize(text, values)
    if "<year_now>" not in values:
        return text

    def number(key: str) -> Decimal | None:
        val = values.get(f"<{key}>", "")
        if not val.endswith(" tỷ đồng"):
            return None
        return Decimal(val.split()[0].replace(".", "").replace(",", "."))

    def check(sentence: str) -> str:
        s = sentence.strip()
        if s.startswith("Hàng tồn kho tăng mạnh, cần theo dõi"):
            now, prev = number("inventory_now"), number("inventory_prev")
            if now is None or prev is None or now == prev:
                return ""
            if now > prev:
                return "Hàng tồn kho tăng so với cuối năm trước, cần theo dõi khả năng tiêu thụ."
            return "Hàng tồn kho giảm so với cuối năm trước."
        if s.startswith("Tổng nợ vay vượt vốn chủ sở hữu"):
            debt, equity = number("total_debt_now"), number("equity_now")
            if debt is None or equity is None or debt <= equity:
                previous = number("total_debt_prev")
                if debt is not None and previous is not None and debt > previous:
                    return "Tổng nợ vay tăng so với cuối năm trước, cần theo dõi khả năng trả nợ."
                return ""
        if s.startswith(
            "Lưu chuyển tiền thuần từ hoạt động kinh doanh âm trong khi lợi nhuận sau thuế dương"
        ):
            cash, profit = number("cfo_now"), number("net_profit_now")
            if cash is None or profit is None or cash >= 0 or profit <= 0:
                return ""
        for name, key in (("đầu tư", "cfi"), ("tài chính", "cff")):
            prefix = f"Lưu chuyển tiền thuần từ hoạt động {name} mang giá trị "
            if s.startswith(prefix):
                val = number(key + "_now")
                if not val:
                    return ""
                return prefix + ("âm" if val < 0 else "dương") + " trong năm."
        if re.match(r"Tiền và tương đương tiền cuối kỳ (cao|thấp) hơn", s):
            now, prev = number("closing_cash_now"), number("closing_cash_prev")
            if now is None or prev is None or now == prev:
                return ""
            return (
                "Tiền và tương đương tiền cuối kỳ "
                + ("cao" if now > prev else "thấp")
                + " hơn số dư cuối năm trước."
            )
        tags = [t for t in TAG.findall(s) if t not in YEARS]
        if len(tags) == 1 and tags[0] in values:
            period = tags[0].split("_")[-1][:-1]
            if period == "prev" and re.search(r"\b(cuối kỳ|trong kỳ|trong năm nay)\b", s, re.I):
                return ""
            if period in ("now", "prev"):
                s = re.sub(
                    r"(?i)(?<=năm )(?:20\d\d\b(?![.,]\d)|<year_(?:now|prev)>)",
                    f"<year_{period}>",
                    s,
                )
        return s

    # Preserve empty markers so the existing format validator can reject incomplete drafts.
    parts = re.split(r"(\[[a-z_]+\])|(?<=\.)\s+", text)
    return " ".join(check(part) for part in parts if part).strip()
