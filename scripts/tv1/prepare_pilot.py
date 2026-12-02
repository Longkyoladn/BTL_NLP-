"""Create a pinned explicit text inventory, never download QA annotations.

Run from repository root: python -m scripts.tv1.prepare_pilot
This is an exploratory inventory, not a verified VN30/VN100 membership list.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from src.data.manifest import write_json

REVISION = "706b744564a3ee50100f22180625e17cf3a25bad"
REPO = "HuuDong03uet/ViFinQA"
# Source directory identifiers only; sector/index metadata remains pending.
TICKERS = ("FPT", "HPG", "VNM", "VIC", "VHM", "MSN", "MWG", "PNJ", "GAS", "PLX")


def prepare(root: Path = Path("data/tv1-local")) -> list[dict]:
    with urllib.request.urlopen(
        f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}", timeout=40
    ) as response:
        metadata = json.load(response)
    available = {item["rfilename"] for item in metadata["siblings"]}
    items = []
    # Prefer recent reports across candidate companies and two source report scopes.
    for year in range(2024, 2014, -1):
        for ticker in TICKERS:
            for scope in ("consolidated", "separate"):
                name = f"{ticker}_financial_statements_{year}_{scope}"
                path = f"financial_statements/{ticker}/{year}/{name}/{name}_extracted.txt"
                if path not in available:
                    continue
                items.append(
                    {
                        "source_id": "vifinqa_text_local",
                        "source_url": f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}",
                        "source_path": path,
                        "format": "text",
                        "company_id": ticker,
                        "company_id_status": "source_directory_assertion",
                        "report_type": f"annual_{scope}",
                        "report_scope": scope,
                        "report_year_candidate": year,
                        "period_end": None,
                        "exchange": None,
                        "index_group": None,
                        "sector_type": None,
                        "number_locale": None,
                        "index_membership_status": "pending",
                        "metadata_parser": "vifinqa_period_evidence_v1",
                    }
                )
    items = items[:100]
    write_json(root / "metadata/pilot_items.json", items)
    write_json(
        root / "metadata/pilot_inventory.json",
        {
            "revision": metadata["sha"],
            "available_text_files": sum(path.endswith(".txt") for path in available),
            "selected": len(items),
            "candidate_directory_ids": list(TICKERS),
            "selected_company_ids": sorted({item["company_id"] for item in items}),
            "index_membership": "pending",
            "scope": "exploratory_local_only",
        },
    )
    return items


if __name__ == "__main__":
    prepare()
