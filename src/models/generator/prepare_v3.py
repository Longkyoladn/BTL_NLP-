"""Join TV2 extracts to the existing TV1 pilot without reading test examples."""

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path


def build(source: Path, handoff: Path, dest: Path) -> None:
    manifest = json.loads((source / "tv3_manifest.json").read_bytes())
    if manifest["status"] != "pilot_ai_checked" or set(manifest["splits"]) != {
        "train",
        "validation",
    }:
        raise ValueError("Expected train/validation pilot")
    with zipfile.ZipFile(handoff) as archive:
        for split, meta in manifest["splits"].items():
            data = (source / meta["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError("TV1 checksum mismatch")
            rows = list(map(json.loads, data.splitlines()))
            index = {r["document_id"]: r for r in rows}
            if len(index) != len(rows):
                raise ValueError("Duplicate TV1 document")
            for exp, name in {"M1": "lead-k", "M2": "textrank", "M3": "M3b"}.items():
                seen = set()
                with archive.open(
                    f"tv2-handoff-v2-complete/bundles/{split}/{name}.jsonl"
                ) as stream:
                    for b in map(json.loads, stream):
                        key = b["document_id"]
                        r = index[key]
                        base = r["evidence_bundles"]["M1"]
                        if (
                            key in seen
                            or b["method"] != name
                            or b["status"] != "OK"
                            or b["synthetic"]
                            or b["split"] != split
                            or b["sample_key"] != r["sample_key"]
                            or any(
                                b[k] != base[k]
                                for k in ("facts", "company_id", "period_end", "report_type")
                            )
                        ):
                            raise ValueError(f"Invalid {name} for {key}")
                        seen.add(key)
                        r["evidence_bundles"][exp] = b
                if seen != index.keys():
                    raise ValueError(f"Missing {name} documents")
            for row in rows:
                path = Path(row["document_path"])
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Invalid record path")
                (dest / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / path, dest / path)
            target = dest / f"{split}.jsonl"
            with target.open("wb") as output:
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
            meta.update(path=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    manifest["tv2_methods"] = ["lead-k", "textrank", "M3b"]
    (dest / "tv3_v3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
