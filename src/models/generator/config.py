"""Small, explicit configuration for the BARTpho syllable baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name_or_path: str = Field(default="vinai/bartpho-syllable", min_length=1)
    revision: str | None = None
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    local_files_only: bool = False
    max_input_tokens: int = Field(default=1024, ge=1, le=1024)
    max_new_tokens: int = Field(default=640, ge=1, le=1024)
    use_fact_slots: bool = False
    use_year_slots: bool = False
    hybrid_v4: bool = False
    min_new_tokens: int = Field(default=0, ge=0)
    num_beams: int = Field(default=1, ge=1)
    no_repeat_ngram_size: int = Field(default=3, ge=0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, allow_inf_nan=False)
    task_prefix: str = (
        "Tóm tắt bằng chứng báo cáo tài chính thành 250-400 từ tiếng Việt. "
        "Chỉ sử dụng thông tin trong bằng chứng, giữ đúng số liệu, đơn vị và kỳ. "
        "Nếu thiếu giải trình, ghi: chưa có giải trình trong tài liệu nguồn. "
        "Xuất lần lượt bốn mục với các nhãn: [business_results], "
        "[financial_position_and_cash_flow], [main_drivers], [risks_and_watch_items]."
    )

    @model_validator(mode="after")
    def _check_lengths(self) -> GeneratorConfig:
        if self.hybrid_v4 and not self.use_year_slots:
            raise ValueError("V4 requires year and financial slots")
        if self.use_year_slots and not self.use_fact_slots:
            raise ValueError("Year slots require fact slots")
        if self.min_new_tokens > self.max_new_tokens:
            raise ValueError("min_new_tokens must not exceed max_new_tokens")
        return self

    @classmethod
    def from_json(cls, path: Path) -> GeneratorConfig:
        payload = json.loads(path.read_text(encoding="utf-8"))
        name = payload.get("model_name_or_path", "") if isinstance(payload, dict) else ""
        if isinstance(name, str) and (name == "." or name.startswith(("./", "../"))):
            payload["model_name_or_path"] = str((path.parent / name).resolve())
        return cls.model_validate(payload)

    def generation_kwargs(self) -> dict[str, int | float | bool]:
        return {
            "do_sample": False,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": self.min_new_tokens,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "repetition_penalty": self.repetition_penalty,
        }
