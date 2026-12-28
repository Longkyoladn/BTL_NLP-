import pytest

from src.models.generator.config import GeneratorConfig
from src.models.generator.slots import MARKERS, ground, restore


def test_v4_uses_only_visible_values_and_correct_period():
    slots = {
        "<year_now>": "2024",
        "<year_prev>": "2023",
        "<revenue_now>": "200,00 tỷ đồng",
        "<gross_margin_now>": "20,00%",
        "<cfo_now>": "-2,00 tỷ đồng",
        "<receivables_now>": "48,00 tỷ đồng",
        "<inventory_prev>": "30,00 tỷ đồng",
    }
    text = (
        " ".join(MARKERS)
        + " Doanh thu thuần 888,00 tỷ đồng. Dòng tiền kinh doanh <gross_margin_now>. Tổng phải thu <inventory_prev>. Hàng tồn kho cuối kỳ là <inventory_prev>."
    )
    out = restore(ground(text + " " + MARKERS[-1], slots, hybrid_v4=True), slots)
    assert out.count(MARKERS[-1]) == 1
    assert "200,00 tỷ đồng" in out and "-2,00 tỷ đồng" in out
    assert not any(v in out for v in ("888,00", "30,00", "48,00", "20,00%"))
    with pytest.raises(ValueError):
        ground(text.replace(MARKERS[0], ""), slots, hybrid_v4=True)
    with pytest.raises(ValueError):
        GeneratorConfig(hybrid_v4=True)


def test_wrong_unit_and_missing_year():
    text = " ".join(MARKERS) + " Doanh thu thuần."
    values = {"<year_now>": "2025", "<year_prev>": "2024", "<revenue_now>": "100,00%"}
    assert "<revenue_now>" not in ground(text, values, hybrid_v4=True)
    with pytest.raises(ValueError):
        ground(text, {}, hybrid_v4=True)
