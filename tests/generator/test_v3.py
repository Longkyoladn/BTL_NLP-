import pytest

from src.models.generator.config import GeneratorConfig
from src.models.generator.slots import ground, mask, restore, years


def test_period_slots():
    v = {**years({"period_end": "2024-12-31"}), "<revenue_now>": "12,45 tỷ đồng"}
    src = "Năm 2024, doanh thu đạt 12,45 tỷ đồng. Cuối năm 2023."
    assert restore(mask(src, v), v) == src
    assert mask(src, v).count("<year_") == 2
    assert "năm 2024" in restore(ground("Trong năm 2023, doanh thu đạt <revenue_now> .", v), v)
    with pytest.raises(ValueError):
        GeneratorConfig(use_year_slots=True)


def test_risk_checks():
    v = {**years({"period_end": "2024-12-31"}), "<inventory_prev>": "1.000,00 tỷ đồng"}
    text = "Hàng tồn kho tăng mạnh, cần theo dõi. Hàng tồn kho cuối kỳ là <inventory_prev> ."
    assert ground(text, {}) == text
    assert not ground(text, v)
    assert "giảm" in ground(text, {**v, "<inventory_now>": "999,99 tỷ đồng"})
    assert "tăng" in ground(text, {**v, "<inventory_now>": "1.001,00 tỷ đồng"})
    assert "âm" in ground(
        "Lưu chuyển tiền thuần từ hoạt động đầu tư mang giá trị dương trong năm.",
        {**v, "<cfi_now>": "-1,00 tỷ đồng"},
    )
