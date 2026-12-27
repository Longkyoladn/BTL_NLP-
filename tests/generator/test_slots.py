import pytest

from src.models.generator.slots import display, mapping, mask, restore, token_for


def test_visible_only():
    def fact(name, period, value):
        return dict(metric="revenue", period=period, value=value, unit="VND", fact_id=name)

    b = {
        "period_end": "2020-12-31",
        "facts": [fact("a", "2020-FY", "3025337455580"), fact("b", "2019-FY", "2545676753341")],
    }
    slots = mapping(b, ["a"])
    assert slots == {"<revenue_now>": "3.025,34 tỷ đồng"}
    text = "BWE đạt 3.025,34 tỷ đồng. Kỳ trước 2.545,68 tỷ đồng."
    masked = mask(text, slots)
    assert masked == "BWE đạt <revenue_now>. Kỳ trước 2.545,68 tỷ đồng."
    assert restore(masked, slots) == text
    with pytest.raises(ValueError):
        restore("<revenue_prev>", slots)
    with pytest.raises(ValueError):
        restore("<unknown>", slots)
    assert token_for("revenue", "2018-FY", "2020") == ""


def test_units_sign_and_ambiguity():
    assert display("-1285000000", "VND") == "-1,29 tỷ đồng"
    assert display("18.842", "percent") == "18,84%"
    assert display("1250", "million_VND") == "1,25 tỷ đồng"
    with pytest.raises(ValueError):
        display("13", "USD")
    text = "Biên lãi 18,84%."
    assert mask(text, {"<net_margin_now>": "18,84%", "<gross_margin_now>": "18,84%"}) == text
    assert mask("18,84 tỷ đồng", {"<net_margin_now>": "18,84%"}) == "18,84 tỷ đồng"
